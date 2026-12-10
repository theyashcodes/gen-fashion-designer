"""Gradio UI for the Generative Fashion Designer with Auth, PostgreSQL chat history & Sidebar."""
import argparse
import logging
import os
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # lets `python app/app.py` import src

import gradio as gr  # noqa: E402

from src.auth import create_session_token, verify_session_token  # noqa: E402
from src.config import load_config  # noqa: E402
from src.db import Database  # noqa: E402
from src.generate import FashionGenerator  # noqa: E402
from src.paths import get_env, get_paths, setup_logging  # noqa: E402

UI_LABELS = {"sd_lora": "Diffusion (LoRA)", "sd_base": "Diffusion (Base)", "gan": "GAN (cDCGAN-128)"}
EXAMPLE_IDS = [1, 4, 7, 9, 14]
MAX_SEED = 2_147_483_647
FOOTER = ("Trained on DeepFashion-MultiModal (non-commercial research use only). "
          "GLA University, JOVAC project. Mentor: Mr. Shivanshu Upadhyay.")

APP_CSS = """
@property --rotation {
  syntax: '<angle>';
  inherits: false;
  initial-value: 0deg;
}
@keyframes rotate-gradient {
  to { --rotation: 360deg; }
}
@keyframes gfdFloatA {
  0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
  50% { transform: translate3d(4vw, 3vh, 0) scale(1.08); }
}
@keyframes gfdFloatB {
  0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
  50% { transform: translate3d(-4vw, -3vh, 0) scale(1.06); }
}
body::before, body::after {
  content: ""; position: fixed; border-radius: 50%; filter: blur(90px);
  opacity: 0.22; pointer-events: none; z-index: 0; will-change: transform;
}
body::before {
  width: 42vw; height: 42vw; top: -10vh; left: -8vw;
  background: radial-gradient(circle, #6366f1, transparent 70%);
  animation: gfdFloatA 18s ease-in-out infinite;
}
body::after {
  width: 38vw; height: 38vw; bottom: -10vh; right: -8vw;
  background: radial-gradient(circle, #ec4899, transparent 70%);
  animation: gfdFloatB 22s ease-in-out infinite;
}
.gradio-container { max-width: 920px !important; margin: 0 auto !important; padding-top: 12px !important;
                    position: relative; z-index: 1; }
#gfd-auth-card { max-width: 420px; margin: 6vh auto; padding: 24px; border-radius: 18px;
                 border: 1px solid rgba(128, 128, 128, 0.25); background: rgba(20, 20, 28, 0.55);
                 backdrop-filter: blur(14px); }
#gfd-header { text-align: center; margin-bottom: 8px; }
#gfd-header h1 { font-size: 1.65rem; font-weight: 600; margin-bottom: 2px; }
#gfd-header p { font-size: 0.92rem; opacity: 0.72; margin: 0; }
#gfd-chatbot, #gfd-composer {
  --border-size: 2.5px;
  --gfd-grad: conic-gradient(
    from var(--rotation) at 50% 50% in oklab,
    oklch(0.63 0.2 251.22) 27%,
    oklch(0.67 0.21 25.81) 33%,
    oklch(0.9 0.19 93.93) 41%,
    oklch(0.79 0.25 150.49) 49%,
    oklch(0.63 0.2 251.22) 65%,
    oklch(0.72 0.21 150.89) 93%,
    oklch(0.63 0.2 251.22)
  );
  position: relative !important;
  overflow: visible !important;
  border: none !important;
  animation: rotate-gradient 5s infinite linear;
}
#gfd-chatbot::before, #gfd-composer::before {
  content: ""; position: absolute; inset: calc(var(--border-size) * -1);
  border-radius: inherit; background: var(--gfd-grad); z-index: -1;
  filter: blur(10px); opacity: 0.45; pointer-events: none;
}
#gfd-chatbot::after, #gfd-composer::after {
  content: ""; position: absolute; inset: 0; border-radius: inherit;
  padding: var(--border-size); background: var(--gfd-grad);
  -webkit-mask: linear-gradient(#fff 0 0) content-box, linear-gradient(#fff 0 0);
  -webkit-mask-composite: xor; mask-composite: exclude;
  pointer-events: none; z-index: 5;
}
#gfd-composer { border-radius: 9999px !important; padding: 6px 12px;
                background: rgba(128, 128, 128, 0.08); align-items: center; gap: 8px; }
#gfd-composer textarea { border: none !important; box-shadow: none !important; background: transparent !important; }
#gfd-send { border-radius: 9999px !important; min-width: 96px !important; height: 40px !important; }
#gfd-footer { text-align: center; font-size: 0.78rem; opacity: 0.6; margin-top: 6px; }
footer { display: none !important; }
#gfd-new-chat { min-width: 0 !important; padding: 4px 12px !important; font-size: 13px !important;
                border-radius: 10px !important; }
"""


def _seed_text(seeds: list) -> str:
    return str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}"


def _save_temp_png(img) -> str:
    out_dir = Path(tempfile.gettempdir()) / "gfd_ui"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{uuid.uuid4().hex}.png"
    img.save(path, format="PNG")
    return str(path)


def _image_component(path: str) -> gr.Image:
    return gr.Image(value=path, show_download_button=True, show_fullscreen_button=True, show_label=False)


def _format_history(msgs: list[dict]) -> list[dict]:
    formatted = []
    for m in msgs:
        c = m["content"]
        if isinstance(c, dict) and "path" in c:
            formatted.append({"role": m["role"], "content": _image_component(c["path"])})
        else:
            formatted.append(m)
    return formatted


def _chat_choices(db: Database, user_id: int) -> list[tuple[str, int]]:
    return [(c["title"], c["id"]) for c in db.list_chats(user_id)]


def build_ui(gen: FashionGenerator, db: Database | None = None) -> gr.Blocks:
    """Build a Claude/ChatGPT-style Gradio UI with Email/Password auth and persistent chats."""
    cfg = gen.cfg
    db = db or Database(sqlite_path=Path(get_paths(cfg["smoke"])["outputs"]) / "gfd.db")
    choices = [(UI_LABELS[m], m) for m in gen.available_models]
    default = cfg["generate"]["default_model"]
    default = default if default in gen.available_models else (gen.available_models[0] if choices else None)
    cpu_note = (" *(Running on CPU — generation may take a few minutes per image.)*"
                if gen.device == "cpu" and gen.pipe is not None else "")

    def _require_user(token: str) -> dict:
        payload = verify_session_token(token)
        if not payload:
            raise gr.Error("Session expired. Please sign in again.")
        return payload

    def _enter_workspace(user: dict):
        token = create_session_token(user["id"], user["email"])
        chats = _chat_choices(db, user["id"])
        active_id = chats[0][1] if chats else None
        msgs = _format_history(db.get_chat_messages(active_id, user["id"])) if active_id else []
        return (
            token,
            active_id,
            gr.update(visible=False),
            gr.update(visible=True),
            gr.update(visible=True),
            f"**Signed in as:** `{user['email']}`",
            gr.update(choices=chats, value=active_id),
            msgs,
            "",
        )

    def handle_login(email, password):
        user = db.authenticate_user(email, password)
        if not user:
            raise gr.Error("Invalid email or password.")
        return _enter_workspace(user)

    def handle_register(email, password, confirm):
        if (password or "") != (confirm or ""):
            raise gr.Error("Passwords do not match.")
        try:
            user = db.register_user(email, password)
        except ValueError as err:
            raise gr.Error(str(err)) from err
        return _enter_workspace(user)

    def handle_logout():
        return (
            "",
            None,
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=False),
            "",
            gr.update(choices=[], value=None),
            [],
            "",
        )

    def handle_new_chat(token):
        _require_user(token)
        return None, gr.update(value=None), [], ""

    def handle_select_chat(chat_id, token):
        user = _require_user(token)
        if not chat_id:
            return None, []
        return int(chat_id), _format_history(db.get_chat_messages(int(chat_id), user["uid"]))

    def handle_delete_chat(chat_id, token):
        user = _require_user(token)
        if chat_id:
            db.delete_chat(int(chat_id), user["uid"])
        chats = _chat_choices(db, user["uid"])
        next_id = chats[0][1] if chats else None
        msgs = _format_history(db.get_chat_messages(next_id, user["uid"])) if next_id else []
        return next_id, gr.update(choices=chats, value=next_id), msgs

    def respond(prompt, history, token, chat_id, model, n, seed, steps, guidance, resolution):
        user = _require_user(token)
        uid = user["uid"]
        prompt_text = (prompt or "").strip()
        if len(prompt_text) < 3:
            raise gr.Error("Please describe the outfit you want to design (at least 3 characters).")
        if len(prompt_text) > 300:
            raise gr.Error("Please keep your description under 300 characters.")
        if model not in gen.available_models:
            raise gr.Error("Selected model is currently unavailable.")
        seed = int(seed if seed is not None else -1)
        if seed != -1 and not 0 <= seed <= MAX_SEED:
            raise gr.Error(f"Seed must be -1 (random) or between 0 and {MAX_SEED}.")
        n = max(1, min(int(n), cfg["generate"]["max_images"]))
        if seed != -1 and seed + n - 1 > MAX_SEED:
            seed = MAX_SEED - n + 1

        if not chat_id:
            chat_id = db.create_chat(uid, prompt_text[:48])

        history = list(history or [])
        history.append({"role": "user", "content": prompt_text})
        db.add_message(int(chat_id), uid, "user", prompt_text)

        try:
            out = gen.generate(prompt_text, model=model, seed=seed, n=n, steps=int(steps),
                               guidance=float(guidance), resolution=int(resolution))
        except RuntimeError as err:
            raise gr.Error(str(err)) from err

        for img in out["images"]:
            history.append({"role": "assistant", "content": _image_component(_save_temp_png(img))})
            db.add_message(int(chat_id), uid, "assistant", "[design]", image=img)

        noun = "design" if len(out["images"]) == 1 else "designs"
        meta = f"Generated {len(out['images'])} {noun} in {out['seconds']:.1f}s · seed `{_seed_text(out['seeds'])}`"
        if out["truncated"]:
            meta += " · prompt trimmed to 77 tokens"
        if out["nsfw_hidden"]:
            meta += f" · {out['nsfw_hidden']} filtered"
        history.append({"role": "assistant", "content": meta})
        db.add_message(int(chat_id), uid, "assistant", meta)

        chats = _chat_choices(db, uid)
        return "", history, int(chat_id), gr.update(choices=chats, value=int(chat_id))

    theme = gr.themes.Soft(primary_hue="neutral", neutral_hue="zinc")
    with gr.Blocks(title="Generative Fashion Designer", theme=theme, css=APP_CSS) as demo:
        session_token = gr.State("")
        active_chat_id = gr.State(None)

        with gr.Sidebar(visible=False, open=True) as sidebar:
            with gr.Row():
                gr.Markdown("### Chats")
                new_chat_btn = gr.Button("+ New", variant="secondary", size="sm", elem_id="gfd-new-chat")
            user_badge = gr.Markdown("")
            chat_list = gr.Radio(choices=[], value=None, label="Saved Chats")
            with gr.Row():
                delete_chat_btn = gr.Button("Delete Chat", variant="secondary", size="sm")
                logout_btn = gr.Button("Sign Out", variant="secondary", size="sm")

        with gr.Column(visible=True, elem_id="gfd-auth-card") as auth_view:
            gr.Markdown("# Generative Fashion Designer\nSign in with your email to save and manage designs.",
                        elem_id="gfd-header")
            with gr.Tabs():
                with gr.Tab("Sign In"):
                    login_email = gr.Textbox(label="Email", placeholder="you@example.com")
                    login_pw = gr.Textbox(label="Password", type="password", placeholder="••••••••")
                    login_btn = gr.Button("Sign In", variant="primary")
                with gr.Tab("Create Account"):
                    reg_email = gr.Textbox(label="Email", placeholder="you@example.com")
                    reg_pw = gr.Textbox(label="Password (min 8 chars)", type="password", placeholder="••••••••")
                    reg_confirm = gr.Textbox(label="Confirm Password", type="password", placeholder="••••••••")
                    reg_btn = gr.Button("Create Account", variant="primary")

        with gr.Column(visible=False) as main_view:
            gr.Markdown("# Generative Fashion Designer\n"
                        f"Describe any outfit to generate custom clothing design concepts.{cpu_note}",
                        elem_id="gfd-header")
            chatbot = gr.Chatbot(
                elem_id="gfd-chatbot",
                type="messages",
                allow_tags=False,
                allow_file_downloads=True,
                show_label=False,
                height=500,
                placeholder="### What outfit would you like to design today?\n"
                            "Type a description below or pick an example to get started.",
            )
            with gr.Row(elem_id="gfd-composer"):
                prompt = gr.Textbox(
                    show_label=False,
                    placeholder="Describe an outfit... (e.g. a red floral sleeveless summer dress with a V-neck)",
                    lines=1,
                    max_lines=4,
                    scale=8,
                    container=False,
                    autofocus=True,
                )
                send_btn = gr.Button("Generate", variant="primary", elem_id="gfd-send", scale=1)

            with gr.Column(elem_id="gfd-examples"):
                gr.Examples(examples=[[cfg["prompts"][i]] for i in EXAMPLE_IDS], inputs=[prompt],
                            label="Try an example")

            default_steps = (cfg["generate"]["steps"] if gen.device == "cuda"
                             else (min(8, cfg["generate"]["steps"]) if gen.device == "cpu"
                                   else min(10, cfg["generate"]["steps"])))
            default_res = (cfg["sd"]["resolution"] if gen.device == "cuda"
                           else (min(256, cfg["sd"]["resolution"]) if gen.device == "cpu"
                                 else min(320, cfg["sd"]["resolution"])))
            default_guidance = 1.0 if gen.device == "cpu" else cfg["generate"]["guidance_scale"]
            max_steps = 50 if gen.device == "cuda" else 20
            max_n = cfg["generate"]["max_images"] if gen.device == "cuda" else min(2, cfg["generate"]["max_images"])

            with gr.Accordion("Design Settings", open=False, elem_id="gfd-settings"):
                with gr.Row():
                    model = gr.Radio(choices=choices, value=default, label="Model",
                                     visible=len(choices) > 1)
                    n = gr.Slider(1, max_n, step=1, value=1, label="Number of designs")
                with gr.Row(visible=default != "gan") as advanced:
                    steps = gr.Slider(min(6, cfg["generate"]["steps"]), max_steps, step=1,
                                      value=default_steps, label="Quality Steps")
                    guidance = gr.Slider(1.0, 12.0, step=0.5, value=default_guidance,
                                         label="Prompt Adherence")
                    resolution = gr.Slider(min(256, cfg["sd"]["resolution"]), 512, step=64,
                                           value=default_res, label="Resolution (px)")
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 = random)")
            gr.Markdown(FOOTER, elem_id="gfd-footer")

        auth_outputs = [session_token, active_chat_id, auth_view, main_view, sidebar,
                        user_badge, chat_list, chatbot, prompt]
        login_btn.click(handle_login, inputs=[login_email, login_pw], outputs=auth_outputs)
        reg_btn.click(handle_register, inputs=[reg_email, reg_pw, reg_confirm], outputs=auth_outputs)
        logout_btn.click(handle_logout, outputs=auth_outputs)

        new_chat_btn.click(handle_new_chat, inputs=[session_token],
                           outputs=[active_chat_id, chat_list, chatbot, prompt])
        chat_list.input(handle_select_chat, inputs=[chat_list, session_token],
                        outputs=[active_chat_id, chatbot])
        delete_chat_btn.click(handle_delete_chat, inputs=[active_chat_id, session_token],
                              outputs=[active_chat_id, chat_list, chatbot])

        gen_inputs = [prompt, chatbot, session_token, active_chat_id, model, n, seed, steps, guidance, resolution]
        gen_outputs = [prompt, chatbot, active_chat_id, chat_list]
        model.change(lambda m: gr.update(visible=m != "gan"), inputs=model, outputs=advanced)
        prompt.submit(respond, inputs=gen_inputs, outputs=gen_outputs)
        send_btn.click(respond, inputs=gen_inputs, outputs=gen_outputs)
    return demo


def main(argv: list[str] | None = None) -> None:
    """Load models and launch the app."""
    parser = argparse.ArgumentParser(description="Generative Fashion Designer app")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--share", action="store_true", default=None)
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    args = parser.parse_args(argv)
    cfg = load_config(args.smoke)
    setup_logging(get_paths(cfg["smoke"]), "app")
    notebook = get_env() in ("kaggle", "colab")
    share = notebook if args.share is None else args.share
    gen = FashionGenerator(cfg, safety_checker=False if not notebook else None)
    if not gen.available_models:
        raise SystemExit("No models could be loaded. Stable Diffusion needs internet access or a cached "
                         "download (run once online, or unset HF_HUB_OFFLINE). The GAN needs "
                         "weights/gan/generator.pt (python -m src.train_gan, or copy it from the "
                         "gfd-weights dataset).")
    db = Database(sqlite_path=Path(get_paths(cfg["smoke"])["outputs"]) / "gfd.db")
    logging.info("Available models: %s", gen.available_models)
    demo = build_ui(gen, db=db)
    bind_all = notebook or bool(os.environ.get("PORT"))
    demo.queue(max_size=8).launch(share=share, server_name="0.0.0.0" if bind_all else "127.0.0.1",
                                  server_port=args.port, show_api=False)


if __name__ == "__main__":
    main()
