"""XGBoost, LightGBM, Keras, PyTorch and Polars under the existing rule codes."""

from pathlib import Path
from tempfile import TemporaryDirectory
import textwrap
import unittest

from pipeguard.cli import scan


SPLIT = "from sklearn.model_selection import train_test_split as split\n"
PARTS = SPLIT + "X_train, X_test, y_train, y_test = split(X, y)\n"


def findings(prefix, source=""):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "training.py"
        path.write_text(prefix + textwrap.dedent(source), encoding="utf-8")
        diagnostics, errors = scan(path)
    if errors:
        raise AssertionError(errors)
    return {(d.line, d.code) for d in diagnostics}


class BoosterTests(unittest.TestCase):
    XGB = PARTS + ("import xgboost as xgb\n"
                   "dtrain = xgb.DMatrix(X_train, label=y_train)\n"
                   "dtest = xgb.DMatrix(X_test, label=y_test)\n")
    LGB = PARTS + ("import lightgbm as lgb\n"
                   "dtrain = lgb.Dataset(X_train, y_train)\n"
                   "dtest = lgb.Dataset(X_test, y_test, reference=dtrain)\n")

    def test_xgboost_early_stopping_on_the_test_partition(self):
        for call in (
            'xgb.train(p, dtrain, evals=[(dtest, "t")], early_stopping_rounds=10)',
            'xgb.train(p, dtrain, 100, [(dtrain, "a"), (dtest, "t")], early_stopping_rounds=k)',
            'xgb.train(p, dtrain, evals=[(dtest, "t")],'
            ' callbacks=[xgb.callback.EarlyStopping(rounds=5)])',
        ):
            with self.subTest(call=call):
                self.assertEqual(findings(self.XGB, call), {(6, "PG005")})

    def test_evals_in_a_variable(self):
        self.assertEqual(findings(self.XGB, """\
            watch = [(dtrain, "train"), (dtest, "test")]
            xgb.train(p, dtrain, evals=watch, early_stopping_rounds=10)
        """), {(7, "PG005")})

    def test_evals_without_early_stopping_only_log(self):
        for call in (
            'xgb.train(p, dtrain, evals=[(dtest, "t")])',
            'xgb.train(p, dtrain, evals=[(dtest, "t")], early_stopping_rounds=None)',
            # XGBoost stops on the last entry of evals.
            'xgb.train(p, dtrain, evals=[(dtest, "t"), (dtrain, "a")], early_stopping_rounds=5)',
        ):
            with self.subTest(call=call):
                self.assertEqual(findings(self.XGB, call), set())

    def test_early_stopping_on_validation_data_is_clean(self):
        self.assertEqual(findings(PARTS, """\
            import xgboost as xgb
            X_fit, X_val, y_fit, y_val = split(X_train, y_train)
            dfit, dval = xgb.DMatrix(X_fit, y_fit), xgb.DMatrix(X_val, y_val)
            bst = xgb.train(p, dfit, evals=[(dval, "v")], early_stopping_rounds=5)
            bst.predict(xgb.DMatrix(X_test))
        """), set())

    def test_lightgbm_early_stopping_on_the_test_partition(self):
        for call in (
            "lgb.train(p, dtrain, valid_sets=[dtest], callbacks=[lgb.early_stopping(10)])",
            "lgb.train(p, dtrain, valid_sets=dtest, early_stopping_rounds=10)",
            "lgb.train(p, dtrain, 100, [dtest, dtrain], early_stopping_rounds=10)",
            'lgb.train({"early_stopping_round": 10}, dtrain, valid_sets=[dtest])',
        ):
            with self.subTest(call=call):
                self.assertEqual(findings(self.LGB, call), {(6, "PG005")})

    def test_lightgbm_early_stopping_through_variables(self):
        self.assertEqual(findings(self.LGB, """\
            params = {"objective": "binary", "n_iter_no_change": 10}
            held = dtrain.create_valid(X_test, y_test)
            lgb.train(params, dtrain, valid_sets=[held])
        """), {(8, "PG005")})

    def test_lightgbm_without_early_stopping_or_test_data(self):
        for call in (
            "lgb.train(p, dtrain, valid_sets=[dtest])",
            "lgb.train(p, dtrain, valid_sets=[dtest], callbacks=[lgb.log_evaluation(10)])",
            'lgb.train({"early_stopping_round": 0}, dtrain, valid_sets=[dtest])',
            "lgb.train(p, dtrain, valid_sets=[dtrain], early_stopping_rounds=10)",
        ):
            with self.subTest(call=call):
                self.assertEqual(findings(self.LGB, call), set())

    def test_directly_imported_train(self):
        self.assertEqual(findings(PARTS, """\
            from lightgbm import Dataset, early_stopping, train
            train(p, Dataset(X_train, y_train), valid_sets=[Dataset(X_test, y_test)],
                  callbacks=[early_stopping(5)])
        """), {(4, "PG005")})

    def test_booster_trained_on_the_test_partition(self):
        self.assertEqual(findings(self.XGB, "bst = xgb.train(p, dtest)\n"), {(6, "PG005")})

    def test_booster_trained_before_the_split(self):
        self.assertEqual(findings(SPLIT, """\
            import xgboost as xgb
            bst = xgb.train(p, xgb.DMatrix(X, y))
            X_train, X_test, y_train, y_test = split(X, y)
            bst.predict(xgb.DMatrix(X_test))
        """), {(5, "PG005")})

    def test_boosters_compared_on_the_test_partition(self):
        self.assertEqual(findings(self.XGB, """\
            from sklearn.metrics import log_loss
            first = xgb.train(p, dtrain)
            second = xgb.train(q, dtrain)
            log_loss(y_test, first.predict(dtest))
            log_loss(y_test, second.predict(dtest))
        """), {(10, "PG006")})

    def test_evals_do_not_make_later_predictions_a_test_evaluation(self):
        self.assertEqual(findings(self.XGB, """\
            from sklearn.metrics import log_loss
            for depth in (2, 4):
                bst = xgb.train({"max_depth": depth}, dtrain, evals=[(dtest, "t")])
                log_loss(y_train, bst.predict(dtrain))
        """), set())

    def test_native_cross_validation(self):
        self.assertEqual(findings("", """\
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder, StandardScaler
            X = StandardScaler().fit_transform(X)
            y = LabelEncoder().fit_transform(y)
            xgb.cv(p, xgb.DMatrix(X, label=y), nfold=5)
        """), {(3, "PG004")})


class KerasTests(unittest.TestCase):
    def test_adapt_before_split(self):
        adapted = """\
            import tensorflow as tf
            norm = tf.keras.layers.Normalization()
            norm.adapt(X)
            X_train, X_test, y_train, y_test = split(X, y)
        """
        for use in ("model = tf.keras.Sequential([norm, tf.keras.layers.Dense(1)])",
                    "X_train = norm(X_train)"):
            with self.subTest(use):
                self.assertEqual(findings(SPLIT, adapted + f"    {use}\n"), {(4, "PG001")})
        # What an unused layer learned reaches nothing.
        self.assertEqual(findings(SPLIT, adapted), set())

    def test_adapt_on_the_test_partition(self):
        self.assertEqual(findings(PARTS, """\
            from keras import layers
            vectorize = layers.TextVectorization(max_tokens=100)
            vectorize.adapt(X_test)
        """), {(5, "PG002")})

    def test_adapt_on_the_training_partition_is_clean(self):
        self.assertEqual(findings(PARTS, """\
            from tensorflow.keras.layers import Normalization
            norm = Normalization()
            norm.adapt(X_train)
            train, test = norm(X_train), norm(X_test)
        """), set())

    def test_layer_call_applies_the_adapted_state(self):
        self.assertEqual(findings(SPLIT, """\
            from tensorflow.keras.layers.experimental.preprocessing import Normalization
            norm = Normalization()
            norm.adapt(df["a"])
            X_train, X_test = split(norm(df["a"]))
        """), {(4, "PG001")})

    def test_tokenizer_before_split(self):
        self.assertEqual(findings(SPLIT, """\
            from tensorflow.keras.preprocessing.text import Tokenizer
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            tok = Tokenizer(num_words=100)
            tok.fit_on_texts(texts=df["text"])
            X = pad_sequences(tok.texts_to_sequences(df["text"]))
            X_train, X_test, y_train, y_test = split(X, y)
        """), {(5, "PG001")})

    def test_tokenizer_on_both_partitions(self):
        self.assertEqual(findings(PARTS, """\
            from keras.preprocessing.text import Tokenizer
            tok = Tokenizer()
            tok.fit_on_texts(list(X_train) + list(X_test))
        """), {(5, "PG002")})

    def test_tokenizer_on_the_target_is_clean(self):
        self.assertEqual(findings(SPLIT, """\
            from keras.preprocessing.text import Tokenizer
            tok = Tokenizer()
            tok.fit_on_texts(labels)
            y = tok.texts_to_sequences(labels)
            X_train, X_test, y_train, y_test = split(X, y)
        """), set())

    def test_layers_that_learn_nothing_and_unrelated_names(self):
        self.assertEqual(findings(SPLIT, """\
            import keras
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained("bert")
            X = tok(X)
            X = keras.layers.Rescaling(1 / 255)(X)
            X = keras.layers.BatchNormalization()(X)
            X_train, X_test, y_train, y_test = split(X, y)
        """), set())

    def test_evaluate_compares_models_on_the_test_partition(self):
        self.assertEqual(findings(PARTS, """\
            from keras.models import Sequential
            small, large = Sequential([a]), Sequential([a, b])
            small.fit(X_train, y_train)
            large.fit(x=X_train, y=y_train)
            small.evaluate(X_test, y_test)
            large.evaluate(x=X_test, y=y_test)
        """), {(8, "PG006")})

    def test_evaluate_of_a_model_built_elsewhere(self):
        self.assertEqual(findings(PARTS, """\
            import tensorflow as tf
            for units in (8, 16):
                model = build(units)
                model.fit(X_train, y_train)
                model.evaluate(X_test, y_test)
        """), {(7, "PG006")})

    def test_one_evaluated_model_is_clean(self):
        self.assertEqual(findings(PARTS, """\
            from keras.models import Sequential, load_model
            from sklearn.metrics import accuracy_score
            model = Sequential([a])
            model.fit(X_train, y_train)
            model.evaluate(X_train, y_train)
            model.evaluate(X_test, y_test)
            accuracy_score(y_test, model.predict(X_test))
            best = load_model("best.keras")
            best.evaluate(X_test, y_test)
        """), set())

    def test_a_reloaded_checkpoint_is_not_another_model(self):
        self.assertEqual(findings(PARTS, """\
            import tensorflow as tf
            from sklearn.metrics import accuracy_score
            model = build()
            model.fit(X_train, y_train)
            model.evaluate(X_test, y_test)
            model = tf.keras.models.load_model("best.keras")
            accuracy_score(y_test, model.predict(X_test))
        """), set())

    def test_loaded_models_compared_with_each_other(self):
        self.assertEqual(findings(PARTS, """\
            from keras.models import load_model
            small, large = load_model("small.keras"), load_model("large.keras")
            small.evaluate(X_test, y_test)
            large.evaluate(X_test, y_test)
        """), {(6, "PG006")})

    def test_unrelated_evaluate_methods_are_not_evaluations(self):
        self.assertEqual(findings(PARTS, """\
            first.evaluate(X_test)
            second.evaluate(X_test)
        """), set())


class TorchTests(unittest.TestCase):
    LOAD = ("import torch\n"
            "from torch.utils.data import DataLoader, Subset, TensorDataset, random_split\n"
            "from sklearn.preprocessing import LabelEncoder, StandardScaler\n")

    def test_scaling_before_random_split(self):
        self.assertEqual(findings(self.LOAD, """\
            X = StandardScaler().fit_transform(X)
            y = LabelEncoder().fit_transform(y)
            data = TensorDataset(torch.tensor(X), torch.tensor(y))
            train, test = random_split(data, [0.8, 0.2])
        """), {(4, "PG001")})

    def test_statistic_before_random_split_of_a_custom_dataset(self):
        self.assertEqual(findings(self.LOAD, """\
            X = (X - X.mean()) / X.std()
            y = LabelEncoder().fit_transform(y)
            data = MyDataset(X, y)
            train, val, test = torch.utils.data.random_split(data, lengths)
        """), {(4, "PG003")})

    def test_partitions_reach_loaders(self):
        self.assertEqual(findings(self.LOAD, """\
            train, test = random_split(TensorDataset(X, y), [80, 20])
            StandardScaler().fit(DataLoader(train, batch_size=8))
            StandardScaler().fit(DataLoader(Subset(test, [1, 2]), batch_size=8))
        """), {(6, "PG002")})

    def test_the_larger_part_is_training_data(self):
        for lengths in ("[0.2, 0.8]", "[n_test, n_train]"):
            with self.subTest(lengths=lengths):
                self.assertEqual(findings(self.LOAD, f"""\
                    test, train = random_split(data, {lengths})
                    StandardScaler().fit(train)
                """), set())

    def test_three_parts(self):
        self.assertEqual(findings(self.LOAD, """\
            train, val, test = random_split(data, [0.8, 0.1, 0.1])
            StandardScaler().fit(train)
            StandardScaler().fit(val)
            StandardScaler().fit(test)
        """), {(6, "PG002"), (7, "PG002")})

    def test_unknown_lengths_assign_no_roles(self):
        self.assertEqual(findings(self.LOAD, """\
            parts = random_split(data, lengths)
            StandardScaler().fit(parts[0])
        """), set())

    def test_subset_by_split_indices(self):
        self.assertEqual(findings(SPLIT + self.LOAD, """\
            train_index, test_index = split(range(100))
            StandardScaler().fit(Subset(data, train_index))
            StandardScaler().fit(Subset(data, test_index))
        """), {(7, "PG002")})


class PolarsTests(unittest.TestCase):
    LOAD = SPLIT + 'import polars as pl\ndf = pl.read_csv("data.csv")\n'

    def test_expression_statistics_before_the_split(self):
        for expression in (
            'pl.col("a") - pl.col("a").mean()',
            'pl.col("a").fill_null(pl.median("a"))',
            'pl.col("a").fill_null(strategy="mean")',
            'pl.col("a").max().over("g")',
            'pl.col("a").qcut(4)',
        ):
            with self.subTest(expression=expression):
                self.assertEqual(findings(self.LOAD, f"""\
                    df = df.with_columns({expression})
                    train, test = split(df)
                """), {(4, "PG003")})

    def test_select_on_a_lazy_frame(self):
        self.assertEqual(findings(SPLIT, """\
            import polars as pl
            X = pl.scan_parquet("data.parquet").select(pl.col("a") / pl.col("a").std()).collect()
            train, test = split(X)
        """), {(3, "PG003")})

    def test_row_wise_expressions_are_clean(self):
        for expression in (
            'pl.col("a").list.mean()',
            'pl.mean_horizontal("a", "b")',
            'pl.col("a").fill_null(strategy="forward")',
            'pl.col("a").fill_null(0)',
            'pl.col("a").cut([1, 2])',
        ):
            with self.subTest(expression=expression):
                self.assertEqual(findings(self.LOAD, f"""\
                    df = df.with_columns({expression})
                    train, test = split(df)
                """), set())

    def test_statistics_inside_held_out_data_are_not_reported(self):
        self.assertEqual(findings(self.LOAD, """\
            train, rest = split(df)
            centre = pl.col("a") - pl.col("a").mean()
            rest = rest.with_columns(centre)
            val, test = split(rest)
        """), set())

    def test_group_statistics_count_only_when_joined_back(self):
        self.assertEqual(findings(self.LOAD, """\
            per_user = df.group_by("user").agg(pl.col("a").mean())
            train, test = split(per_user)
        """), set())
        self.assertEqual(findings(self.LOAD, """\
            per_user = df.group_by("user").agg(pl.col("a").mean())
            df = df.join(per_user, on="user")
            train, test = split(df)
        """), {(4, "PG003")})

    def test_to_dummies(self):
        self.assertEqual(findings(self.LOAD, """\
            X = df.to_dummies("colour")
            train, test = split(X)
            test = test.to_dummies()
        """), {(4, "PG001")})
        self.assertEqual(findings(self.LOAD, """\
            y = df["colour"].to_dummies()
            X_train, X_test, y_train, y_test = split(X, y)
        """), set())

    def test_sampling_with_replacement(self):
        self.assertEqual(findings(self.LOAD, """\
            df = df.sample(n=100, with_replacement=True)
            train, test = split(df)
        """), {(4, "PG005")})

    def test_combined_train_and_test_files(self):
        source = """\
            import polars as pl
            train = pl.read_csv("train.csv")
            test = pl.read_csv("test.csv")
            both = pl.concat([train, test]{how})
            both = both.with_columns(pl.col("a").fill_null(pl.col("a").mean()))
            model.fit(both[:len(train)], y)
        """
        self.assertEqual(findings("", source.format(how="")), {(5, "PG003")})
        self.assertEqual(findings("", source.format(how=', how="horizontal"')), set())


if __name__ == "__main__":
    unittest.main()
