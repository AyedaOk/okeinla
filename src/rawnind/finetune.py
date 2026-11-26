import json
import os
from pathlib import Path

from train_denoiser_bayer2prgb import DenoiserTrainingBayerToProfiledRGB

milestones = (1000, 5000, 10000, *range(20000, 100001, 5000))


class Continuation(DenoiserTrainingBayerToProfiledRGB):
    def train(self, **kwargs):
        next_step = next(s for s in milestones if s > self.step_n)
        kwargs["num_steps"] = min(kwargs["num_steps"], next_step - self.step_n)
        return super().train(**kwargs)

    def save_model(self, step):
        super().save_model(step)
        assert {int(s["step"]) for s in self.optimizer.state.values()} == {11425 + step}
        if step in milestones:
            directory = Path(self.save_dpath).resolve()
            keep = directory / "milestones"
            keep.mkdir(exist_ok=True)
            for suffix in (".pt", ".pt.opt"):
                source = directory / "saved_models" / f"iter_{step}{suffix}"
                if not (keep / source.name).exists():
                    os.link(source, keep / source.name)


if __name__ == "__main__":
    trainer = Continuation()
    assert trainer.count_optimizer_updates and trainer.loss == "rawforge_no_vgg_loss"
    assert trainer.lossf.perceptual_loss is None
    assert {int(s["step"]) for s in trainer.optimizer.state.values()} == {11425 + trainer.init_step}
    assert all(g["lr"] == 2e-6 for g in trainer.optimizer.param_groups)
    held = set(trainer.val_reserve + trainer.test_reserve)
    for loader in (trainer.cleanclean_dataloader, trainer.cleannoisy_dataloader):
        scenes = {row["image_set"] for row in loader.dataset._dataset}
        assert scenes and scenes.isdisjoint(held)
    (Path(trainer.save_dpath) / "verified_split.json").write_text(json.dumps({
        "training": sorted(scenes), "validation": trainer.val_reserve, "test": trainer.test_reserve
    }, indent=2))
    trainer.training_loop()
