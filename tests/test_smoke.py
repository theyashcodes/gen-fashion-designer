"""CPU smoke tests: unit checks plus one end-to-end run of the whole pipeline on synthetic data."""
import shutil
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from PIL import Image

from src.config import load_config
from src.data import name_colour, pad_to_square
from src.paths import REPO, get_env, get_paths


def test_colour_naming():
    palette = load_config(True)["data"]["palette"]
    assert name_colour(np.full((10, 3), (200, 30, 40)), palette) == "red"
    assert name_colour(np.full((10, 3), (250, 250, 250)), palette) == "white"
    assert name_colour(np.full((10, 3), (30, 40, 90)), palette) == "navy"


def test_pad_to_square():
    out = pad_to_square(Image.new("RGB", (750, 1101), (0, 0, 0)), (255, 255, 255))
    assert out.size == (1101, 1101)
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((550, 550)) == (0, 0, 0)


def test_paths_local_and_kaggle(monkeypatch):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.delenv("GFD_ROOT", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    assert get_env() == "local"
    assert get_paths()["work"] == REPO
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    assert get_env() == "kaggle"
    assert get_paths()["work"] == Path("/kaggle/working")
    assert get_paths(smoke=True)["work"] == REPO / ".smoke"


def test_config_merge():
    full, smoke = load_config(False), load_config(True)
    assert not full["smoke"] and smoke["smoke"]
    assert full["lora"]["rank"] == 16 and smoke["lora"]["rank"] == 4
    assert smoke["lora"]["learning_rate"] == full["lora"]["learning_rate"]
    assert len(full["prompts"]) == 15 and smoke["prompts"][1] == full["prompts"][1]


def test_pipeline_smoke(monkeypatch):
    from src import data, evaluate, train_gan, train_lora
    from src.generate import FashionGenerator
    from app.app import build_ui

    paths = get_paths(smoke=True)
    shutil.rmtree(paths["work"], ignore_errors=True)

    data.main(["--smoke", "--synthetic"])
    meta = pd.read_csv(paths["processed"] / "metadata.csv")
    assert len(meta) == 16 and (meta["split"] == "val").sum() == 4

    train_gan.main(["--smoke"])
    assert (paths["weights"] / "gan" / "generator.pt").exists()
    assert (paths["outputs"] / "gan" / "samples" / "epoch_002.png").exists()
    train_gan.main(["--smoke"])
    assert "Resumed from epoch 2" in (paths["outputs"] / "logs" / "train_gan.log").read_text(encoding="utf-8")

    train_lora.main(["--smoke"])
    assert (paths["weights"] / "lora" / "pytorch_lora_weights.safetensors").exists()
    assert (paths["outputs"] / "lora" / "samples" / "step_0002.png").exists()
    train_lora.main(["--smoke"])
    assert "Resumed from step 2" in (paths["outputs"] / "logs" / "train_lora.log").read_text(encoding="utf-8")

    cfg = load_config(True)
    gen = FashionGenerator(cfg)
    assert gen.available_models == ["sd_lora", "sd_base", "gan"]
    for model in gen.available_models:
        a = gen.generate("a red dress", model=model, seed=7, n=2)
        b = gen.generate("a red dress", model=model, seed=7, n=2)
        assert a["seeds"] == [7, 8] and len(a["images"]) == 2
        assert all(np.array_equal(np.array(x), np.array(y)) for x, y in zip(a["images"], b["images"]))
    assert gen.generate(" ".join(["red"] * 90), model="gan")["truncated"]

    evaluate.main(["--smoke"])
    eval_dir = paths["outputs"] / "eval"
    for name in ("results.md", "results.json", "grid_prompts_1-8.png", "grid_prompts_9-15.png",
                 "grid_val_samples.png"):
        assert (eval_dir / name).exists(), name
    lines = (eval_dir / "results.md").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| Model | Resolution | FID (V) | KID x 1000 (V)") and len(lines) == 5

    assert build_ui(gen) is not None

    # SD load failure (offline, no cache) must leave a working GAN-only generator and UI.
    def fail(*args, **kwargs):
        raise OSError("simulated: no network and no cached files")
    monkeypatch.setattr("src.generate.StableDiffusionPipeline.from_pretrained", fail)
    gan_only = FashionGenerator(cfg)
    from src.generate import load_gan
    g = load_gan(paths["weights"] / "gan" / "generator.pt")
    assert g(torch.randn(1, g.z_dim), torch.randn(1, cfg["gan"]["text_dim"])).shape[-2:] == (128, 128)
    assert gan_only.available_models == ["gan"] and gan_only.pipe is None
    out = gan_only.generate("a red dress", model="gan", seed=3, n=1)
    assert out["seeds"] == [3] and out["images"][0].size == (512, 512)
    assert build_ui(gan_only) is not None


def test_auth_and_db_isolation(tmp_path):
    from src.auth import create_session_token, hash_password, verify_password, verify_session_token
    from src.db import Database

    pw_hash = hash_password("StrongPass123!")
    assert verify_password("StrongPass123!", pw_hash)
    assert not verify_password("WrongPass!", pw_hash)

    tok = create_session_token(1, "alice@example.com")
    assert verify_session_token(tok)["uid"] == 1
    assert verify_session_token(tok + "tampered") is None

    db = Database(database_url="", sqlite_path=tmp_path / "test.db")
    u1 = db.register_user("Alice@Example.com", "StrongPass123!")
    u2 = db.register_user("bob@example.com", "AnotherPass123!")
    assert db.authenticate_user("alice@example.com", "StrongPass123!")["id"] == u1["id"]
    assert db.authenticate_user("alice@example.com", "wrong") is None

    cid = db.create_chat(u1["id"], "Summer dress")
    db.add_message(cid, u1["id"], "user", "a red summer dress")
    assert len(db.list_chats(u1["id"])) == 1
    assert len(db.list_chats(u2["id"])) == 0
    assert db.get_chat_messages(cid, u2["id"]) == []
    db.delete_chat(cid, u2["id"])
    assert len(db.list_chats(u1["id"])) == 1
