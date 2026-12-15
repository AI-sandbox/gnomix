import os
import shutil
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from src import visualization


class PlotCmTest(unittest.TestCase):
    def setUp(self):
        self.cm = np.array([[50, 5, 0], [3, 40, 7], [1, 2, 60]])
        self.labels = np.array(["AFR", "EUR", "EAS"])
        self.tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmpdir)
        self.addCleanup(plt.close, "all")

    def test_path_saves_nonblank_png_without_show(self):
        out = os.path.join(self.tmpdir, "cm.png")
        open_before = plt.get_fignums()
        with mock.patch.object(visualization.plt, "show") as show:
            visualization.plot_cm(self.cm, labels=self.labels, path=out)
        show.assert_not_called()
        self.assertEqual(plt.get_fignums(), open_before)  # figure released
        img = mpimg.imread(out)[..., :3]
        self.assertGreater(float(img.std()), 0.0)  # all-white image would be 0

    def test_no_path_still_shows(self):
        with mock.patch.object(visualization.plt, "show") as show:
            visualization.plot_cm(self.cm, labels=self.labels)
        show.assert_called_once()


if __name__ == "__main__":
    unittest.main()
