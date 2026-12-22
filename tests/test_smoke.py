"""Fast checks that run on a CPU without the datasets:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from dataset import PairedSketchDataset, denorm  # noqa: E402
from evaluate import checkerboard_score  # noqa: E402
from models import (UPSAMPLE_MODES, PatchGANDiscriminator, UNetGenerator, init_weights,  # noqa: E402
                    load_generator, save_generator)

SIZE = 64  # small enough to be quick; the networks are the same as at 256 px, only shallower


def generator(mode):
    torch.manual_seed(0)
    G = UNetGenerator(img_size=SIZE, upsample=mode)
    G.apply(init_weights)
    return G


class ModelTests(unittest.TestCase):
    def test_generator_keeps_size_and_range(self):
        for mode in UPSAMPLE_MODES:
            with self.subTest(mode=mode), torch.no_grad():
                out = generator(mode).eval()(torch.randn(2, 3, SIZE, SIZE))
                self.assertEqual(out.shape, (2, 3, SIZE, SIZE))
                self.assertLessEqual(out.abs().max().item(), 1.0)

    def test_discriminator_judges_patches(self):
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            self.assertEqual(PatchGANDiscriminator()(x, x).shape, (1, 1, 30, 30))

    def test_one_training_step_updates_the_generator(self):
        for mode in UPSAMPLE_MODES:
            with self.subTest(mode=mode):
                G, D = generator(mode), PatchGANDiscriminator()
                opt = torch.optim.Adam(G.parameters(), lr=2e-4)
                sketch, real = torch.randn(2, 3, SIZE, SIZE), torch.randn(2, 3, SIZE, SIZE).tanh()
                before = [p.detach().clone() for p in G.parameters()]
                fake = G(sketch)
                pred = D(sketch, fake)
                loss = (torch.nn.functional.binary_cross_entropy_with_logits(pred, torch.ones_like(pred))
                        + 100 * torch.nn.functional.l1_loss(fake, real))
                loss.backward()
                opt.step()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, G.parameters())))

    def test_saved_generator_loads_and_gives_the_same_output(self):
        x = torch.randn(1, 3, SIZE, SIZE)
        for mode in UPSAMPLE_MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                G = generator(mode).eval()
                path = os.path.join(tmp, "g.pt")
                save_generator(G, path, SIZE)
                loaded, size = load_generator(path, "cpu")
                self.assertEqual((size, loaded.upsample), (SIZE, mode))
                with torch.no_grad():
                    torch.testing.assert_close(loaded(x), G(x))


class DataAndMetricTests(unittest.TestCase):
    def test_pair_is_split_into_sketch_and_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "val"))
            pair = Image.new("RGB", (2 * SIZE, SIZE), "white")
            pair.paste((0, 0, 0), (SIZE, 0, 2 * SIZE, SIZE))  # right half (photo) is black
            pair.save(os.path.join(tmp, "val", "a.png"))
            sketch, photo = PairedSketchDataset(tmp, "val", SIZE)[0]
            self.assertEqual(denorm(sketch).min().item(), 1.0)
            self.assertEqual(denorm(photo).max().item(), 0.0)

    def test_checkerboard_score_rises_with_a_grid(self):
        torch.manual_seed(0)
        noise = torch.rand(1, 3, SIZE, SIZE)
        y, x = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
        grid = noise + 0.5 * ((x + y) % 2)
        self.assertGreater(checkerboard_score(grid).item(), 5 * checkerboard_score(noise).item())


if __name__ == "__main__":
    unittest.main()
