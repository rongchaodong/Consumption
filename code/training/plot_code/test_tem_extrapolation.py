"""Check chronology and native-grid matching without real TEM files."""
from pathlib import Path
import tempfile
import unittest

import netCDF4
import numpy as np
import pandas as pd

from evaluate_tem_extrapolation import nearest_coordinate, sample_tem


class TEMMatchingTests(unittest.TestCase):
    def test_native_grid_ties_poles_and_longitude_seam(self):
        index, delta, ties, inside = nearest_coordinate([89.75, 89.5, -90.], np.arange(90., -90., -.5))
        np.testing.assert_array_equal(index, [0, 1, 359])
        np.testing.assert_allclose(delta, [-.25, 0., -.5])
        np.testing.assert_array_equal(ties, [True, False, False])
        np.testing.assert_array_equal(inside, [True, True, False])
        index, delta, _, inside = nearest_coordinate([179.9, -179.75], np.arange(-180., 180., .5), True)
        np.testing.assert_array_equal(index, [0, 0])
        np.testing.assert_allclose(delta, [-.1, .25])
        self.assertTrue(inside.all())

    def test_month_year_axis_order_and_missing_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tem.nc"
            with netCDF4.Dataset(path, "w") as ds:
                for name, values in (("month", np.arange(1, 13)), ("year", [2020, 2019]),
                                     ("longitude", [10., 10.5, 11.]), ("latitude", [50., 49.5, 49., 48.5])):
                    ds.createDimension(name, len(values))
                    ds.createVariable(name, "f8", (name,))[:] = values
                var = ds.createVariable("ch4_oxidation", "f8", ("month", "year", "longitude", "latitude"))
                var.unit = "mg/m2/day"
                var.description = "CH4 oxidation from soil sink"
                data = np.empty((12, 2, 3, 4))
                for month in range(12):
                    for yi, year in enumerate([2020, 2019]):
                        for xi in range(3):
                            for li in range(4):
                                data[month, yi, xi, li] = -((month + 1)*1000 + (year - 2018)*100 + 10*xi + li)
                data[0, 0, 0, 0] = 0.
                data[1, 0, 2, 3] = np.nan
                data[2, 0, 2, 3] = 0.1
                var[:] = data
            frame = pd.DataFrame({"year": [2019, 2020, 2020, 2021, 2020, 2020],
                                  "month": [12, 1, 2, 1, 3, 1],
                                  "latitude": [49.5, 50., 48.5, 50., 48.5, 48.],
                                  "longitude": [10.5, 10., 11., 10., 11., 10.]})
            matched, audit = sample_tem(frame, path)
            np.testing.assert_allclose(matched.tem, [-12111., 0., np.nan, np.nan, .1, np.nan], equal_nan=True)
            self.assertEqual(matched.status.tolist(), ["matched", "matched", "native_tem_missing",
                                                        "year_unavailable", "matched", "outside_tem_grid"])
            self.assertEqual(audit["matched_positive_values_retained"], 1)
            self.assertEqual(audit["scalar_index_checks"], 4)


if __name__ == "__main__":
    unittest.main()
