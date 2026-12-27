"""Synthetic data only. No local CSV or model needed."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_predict, train_test_split

import knn_threshold as m
from train_model import FEATURES


class ThresholdTests(unittest.TestCase):
    def test_scores_and_boundary(self):
        rows, best = m.sweep(
            [1, 0, 1, 0],
            np.array([6, 6, 7, 1]),
        )

        self.assertEqual(best, (6, .8, 2/3, 1, 1, 1, 0, 2))
        self.assertEqual(rows[7], (7, 2/3, 1, .5, 2, 0, 1, 1))
        self.assertEqual(rows[13], (13, 0, 0, 0, 2, 0, 2, 0))

    def test_ties(self):
        self.assertEqual(
            m.sweep([0, 1], np.array([0, 13]))[1].cutoff,
            7,
        )
        self.assertEqual(
            m.sweep([1, 1, 0, 0], np.array([8, 6, 7, 7]))[1].cutoff,
            8,
        )

    def test_wrong_csv_stops_before_loading(self):
        path = Mock()
        path.read_bytes.return_value = b"changed"

        with patch.object(m, "load_dataset") as loader, \
                self.assertRaises(ValueError):
            m.run(path)

        loader.assert_not_called()

    def test_training_only_and_default_parity(self):
        rng = np.random.default_rng(17)
        X = pd.DataFrame(
            rng.normal(size=(768, 8)),
            columns=FEATURES,
        )
        X.loc[::8, "BMI"] = np.nan
        y = pd.Series([0] * 500 + [1] * 268)

        xt, held, yt, _ = train_test_split(
            X, y, test_size=.2, stratify=y, random_state=42
        )

        with patch.object(
            m, "cross_val_predict", wraps=cross_val_predict
        ) as spy:
            rows, best = m.experiment(X, y)

        spy.assert_called_once()
        pipe, features, labels = spy.call_args.args

        pd.testing.assert_frame_equal(features, xt)
        pd.testing.assert_series_equal(labels, yt)

        cv = spy.call_args.kwargs["cv"]
        default = cross_val_predict(
            pipe, xt, yt, cv=cv, method="predict"
        )

        self.assertEqual(
            rows[7][4:],
            tuple(m.confusion_matrix(yt, default).ravel()),
        )
        self.assertTrue(all(sum(r[4:]) == 614 for r in rows))

        # Changing excluded test features must have no effect.
        X.loc[held.index, :] = 1e6
        self.assertEqual(m.experiment(X, y), (rows, best))
