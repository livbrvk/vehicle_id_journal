import sys
import pandas as pd
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import random



from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_error,
    r2_score,
    mean_pinball_loss,
)


import torch
import gpytorch

from sklearn.preprocessing import StandardScaler
from numpy.lib.stride_tricks import sliding_window_view
import statsmodels.api as sm

from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
import scipy
import numbers


# %%
class Naive:
    # each class should get in a n x m matrix for input and n x p for output
    # these are in dicts of x,y,tx and ty
    # so if anyone wants to iterate through the different types, they need to do it alone
    def __init__(self,lookback, horizon):#, training_windows, testing_windows):
        #self.training_windows = training_windows
        #self.testing_windows = testing_windows

        self.lookback = lookback
        self.horizon = horizon


    def fit(self, windows):
        #in reality there is no prediction in the naive class. it just gives the last point as the rest of the points
        #but we should have a fit function because the others have it
        pass
    

    def predict(self, windows):
        x = windows['x']
        mask = ~np.isnan(x)

        last_idx = mask.shape[1] - 1 - np.argmax(mask[:, ::-1], axis=1)

        last_values = np.take_along_axis(
            x,
            last_idx[:, None],
            axis=1
        ).ravel()

        last_values[~mask.any(axis=1)] = np.nan

        return np.repeat(last_values[:, None], self.horizon, axis=1)


    def fit_predict(self, windows):
        self.fit(windows)
        return self.predict(windows)

    def get_bounds(
        self,
        training_windows,
        testing_windows,
        alpha=0.05
    ):
        train_pred = self.predict(training_windows)

        residuals = training_windows["y"] - train_pred

        predictions = self.predict(testing_windows)

        lower = np.full_like(predictions, np.nan, dtype=float)
        upper = np.full_like(predictions, np.nan, dtype=float)

        for h in range(self.horizon):

            r = residuals[:, h]
            r = r[np.isfinite(r)]

            if len(r) == 0:
                continue

            # Empirical residual quantiles
            q_low = np.percentile(r, 100 * alpha / 2)
            q_high = np.percentile(r, 100 * (1 - alpha / 2))

            lower[:, h] = predictions[:, h] + q_low
            upper[:, h] = predictions[:, h] + q_high

        return lower, upper


class KalmanForecast:

    def __init__(self, lookback, horizon):
        self.lookback = lookback
        self.horizon = horizon
        self.params = None

    def _reconstruct_training_series(self, windows):
        x = np.asarray(windows["x"], dtype=float)
        t_x = np.asarray(windows["t_x"])

        if len(x) == 0:
            raise ValueError("No training windows available.")

        # Determine the time step of the original series
        timestamps = pd.to_datetime(t_x.ravel())
        time_diffs = pd.Series(timestamps).diff().dropna()
        freq = time_diffs.median()

        # Infer the step between windows from their start times
        starts = pd.to_datetime(t_x[:, 0])
        if len(starts) > 1:
            start_diffs = pd.Series(starts).diff().dropna()
            step = max(1, int(round(start_diffs.median() / freq)))
        else:
            step = self.horizon

        # Reconstruct the series, accounting for overlap
        series = list(x[0])

        for i in range(1, len(x)):
            series.extend(x[i, -step:])

        return np.asarray(series, dtype=float)

    def fit(self, windows):

        # Sequential windows:
        #
        # x[0] = [1, 2, 3, 4]
        # x[1] = [2, 3, 4, 5]
        # x[2] = [3, 4, 5, 6]
        #
        # Therefore the last value of each window reconstructs
        # the chronological training series.

        train_series = self._reconstruct_training_series(windows)

        model = sm.tsa.UnobservedComponents(
            endog=train_series,
            level='local linear trend'
        )

        fitted = model.fit(disp=False)

        # Save parameters learned from training data
        self.params = fitted.params

        return self

    def predict(self, windows):

        x = windows['x'].astype(float)

        predictions = np.full(
            (x.shape[0], self.horizon),
            np.nan
        )

        for i in range(x.shape[0]):

            history = x[i]

            # Completely missing window
            if np.all(np.isnan(history)):
                continue

            try:

                # Build state-space model for this test window
                model = sm.tsa.UnobservedComponents(
                    endog=history,
                    level='local linear trend'
                )

                # Use parameters estimated on TRAINING data
                fitted = model.filter(self.params)

                predictions[i] = fitted.forecast(
                    steps=self.horizon
                )

            except Exception:
                continue

        return predictions

    def fit_predict(self, windows):

        self.fit(windows)
        return self.predict(windows)
    

    def get_bounds(
        self,
        training_windows,
        testing_windows,
        alpha=0.05
    ):

        x = testing_windows['x'].astype(float)

        lower = np.full(
            (x.shape[0], self.horizon),
            np.nan
        )

        upper = np.full(
            (x.shape[0], self.horizon),
            np.nan
        )

        for i in range(x.shape[0]):

            history = x[i]

            if np.all(np.isnan(history)):
                continue

            try:

                model = sm.tsa.UnobservedComponents(
                    endog=history,
                    level='local linear trend'
                )

                fitted = model.filter(self.params)

                forecast = fitted.get_forecast(
                    steps=self.horizon
                )

                conf_int = forecast.conf_int(
                    alpha=alpha
                )

                lower[i] = conf_int[:, 0]
                upper[i] = conf_int[:, 1]

            except Exception:
                continue

        return lower, upper


class XGBoost:
    """
    NB NB doesn't handle nAn in target, possible to have it in the input but not output.
    Might have to remove it
    """

    def __init__(self, lookback, horizon):
        self.lookback = lookback
        self.horizon = horizon
        self.model = MultiOutputRegressor(XGBRegressor(
            n_estimators = 200,
            max_depth = 3,
            learning_rate = 0.03,
            subsample = 0.8,
            colsample_bytree = 0.8,
            objective = 'reg:squarederror',
            random_state = 42
        ))

    def fit(self, windows):
        self.model.fit(windows['x'], windows['y'])

    def predict(self, windows):
        return self.model.predict(windows['x'])

    def fit_predict(self, windows):
        self.fit(windows)
        return self.predict(windows)




class GPyTorchForecast:
    """
    Sparse Variational Gaussian Process for forecasting.

    Uses:
        - historical signal x
        - relative time of x (dt_x)
        - relative time of target (dt_y)

    One GP is trained for all forecast horizons.

    Designed to replace the sklearn GPR while keeping:
        fit(windows)
        predict(windows)
        fit_predict(windows)

    Parameters
    ----------
    lookback : int
    horizon : int
    num_inducing : int
        Number of inducing points.
    training_iter : int
        Number of optimization iterations.
    learning_rate : float
    device : str
        "cuda" if available, otherwise "cpu".
    """

    def __init__(
        self,
        lookback,
        horizon,
        num_inducing=128,
        training_iter=100,
        learning_rate=0.01,
        device=None,
        random_state = 42
    ):

        self.lookback = lookback
        self.horizon = horizon
        self.num_inducing = num_inducing
        self.training_iter = training_iter
        self.learning_rate = learning_rate
        self.random_state = random_state

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = None
        self.likelihood = None

        self.x_scaler = StandardScaler()
        self.y_scaler = StandardScaler()

    # ---------------------------------------------------------
    # Feature construction
    # ---------------------------------------------------------

    def _make_features(self, windows):

        x = windows["x"].astype(np.float32)
        dt_x = windows["dt_x"].astype(np.float32)
        dt_y = windows["dt_y"].astype(np.float32)

        n = x.shape[0]

        # Repeat every input window for every forecast horizon
        #
        # x:
        #   (n, lookback)
        #
        # becomes:
        #   (n * horizon, lookback)
        #
        x_rep = np.repeat(x, self.horizon, axis=0)

        dt_x_rep = np.repeat(dt_x, self.horizon, axis=0)

        # dt_y is different for each horizon
        dt_y_rep = dt_y.reshape(-1, 1)

        X = np.concatenate(
            [
                x_rep,
                dt_x_rep,
                dt_y_rep
            ],
            axis=1
        )

        return X

    def _make_targets(self, windows):

        y = windows["y"].astype(np.float32)

        # Flatten horizon dimension
        return y.reshape(-1)

    # ---------------------------------------------------------
    # Fit
    # ---------------------------------------------------------

    def fit(self, windows):

        torch.manual_seed(self.random_state)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        X = self._make_features(windows)
        y = self._make_targets(windows)

        # Remove NaN targets
        valid = np.isfinite(y) & np.all(np.isfinite(X), axis=1)

        X = X[valid]
        y = y[valid]

        if len(X) == 0:
            raise ValueError("No valid training samples.")

        # Standardize
        X = self.x_scaler.fit_transform(X)
        y = self.y_scaler.fit_transform(
            y.reshape(-1, 1)
        ).ravel()

        X = torch.tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        y = torch.tensor(
            y,
            dtype=torch.float32,
            device=self.device
        )

        # -----------------------------------------------------
        # Inducing points
        # -----------------------------------------------------

        n_inducing = min(
            self.num_inducing,
            X.shape[0]
        )

        # Random subset of training points
        indices = torch.randperm(
            X.shape[0],
            device=self.device
        )[:n_inducing]

        inducing_points = X[indices].clone()

        # -----------------------------------------------------
        # Variational GP
        # -----------------------------------------------------

        class SparseGP(gpytorch.models.ApproximateGP):

            def __init__(self, inducing_points):

                variational_distribution = (
                    gpytorch.variational.CholeskyVariationalDistribution(
                        inducing_points.size(0)
                    )
                )

                variational_strategy = (
                    gpytorch.variational.VariationalStrategy(
                        self,
                        inducing_points,
                        variational_distribution,
                        learn_inducing_locations=True
                    )
                )

                super().__init__(variational_strategy)

                self.mean_module = gpytorch.means.ConstantMean()

                self.covar_module = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.RBFKernel(
                        ard_num_dims=inducing_points.shape[1]
                    )
                )

            def forward(self, x):

                mean_x = self.mean_module(x)

                covar_x = self.covar_module(x)

                return gpytorch.distributions.MultivariateNormal(
                    mean_x,
                    covar_x
                )

        self.model = SparseGP(inducing_points).to(self.device)

        self.likelihood = (
            gpytorch.likelihoods.GaussianLikelihood()
            .to(self.device)
        )

        # -----------------------------------------------------
        # Training
        # -----------------------------------------------------

        self.model.train()
        self.likelihood.train()

        optimizer = torch.optim.Adam(
            [
                {
                    "params": self.model.parameters()
                },
                {
                    "params": self.likelihood.parameters()
                }
            ],
            lr=self.learning_rate
        )

        mll = gpytorch.mlls.VariationalELBO(
            self.likelihood,
            self.model,
            num_data=y.size(0)
        )

        for i in range(self.training_iter):

            optimizer.zero_grad()

            with gpytorch.settings.cholesky_jitter(
                float_value=1e-3,
                double_value=1e-5
            ):

                output = self.model(X)

                loss = -mll(output, y)

                loss.backward()

                optimizer.step()

        return self

    # ---------------------------------------------------------
    # Predict
    # ---------------------------------------------------------

    def predict(self, windows, return_std=False):

        X = self._make_features(windows)

        valid = np.all(np.isfinite(X), axis=1)

        predictions = np.full(
            X.shape[0],
            np.nan,
            dtype=float
        )

        std = np.full(
            X.shape[0],
            np.nan,
            dtype=float
        )

        if np.any(valid):

            X_valid = self.x_scaler.transform(
                X[valid]
            )

            X_tensor = torch.tensor(
                X_valid,
                dtype=torch.float32,
                device=self.device
            )

            self.model.eval()
            self.likelihood.eval()

            with torch.no_grad(), gpytorch.settings.fast_pred_var():

                posterior = self.likelihood(
                    self.model(X_tensor)
                )

                mean = posterior.mean
                variance = posterior.variance

            mean = mean.cpu().numpy()
            std_valid = torch.sqrt(
                variance
            ).cpu().numpy()

            # Undo standardization
            mean = (
                mean * self.y_scaler.scale_[0]
                + self.y_scaler.mean_[0]
            )

            std_valid = (
                std_valid * self.y_scaler.scale_[0]
            )

            predictions[valid] = mean
            std[valid] = std_valid

        n = windows["x"].shape[0]

        predictions = predictions.reshape(
            n,
            self.horizon
        )

        std = std.reshape(
            n,
            self.horizon
        )

        if return_std:
            return predictions, std

        return predictions

    # ---------------------------------------------------------
    # Fit + predict
    # ---------------------------------------------------------

    def fit_predict(self, windows):

        self.fit(windows)

        return self.predict(windows)

    def get_bounds(
        self,
        training_windows,
        testing_windows,
        alpha=0.05
    ):
        predictions, std = self.predict(
            testing_windows,
            return_std=True
        )

        z = scipy.stats.norm.ppf(1 - alpha / 2)

        lower = predictions - z * std
        upper = predictions + z * std

        return lower, upper



class GRUD(torch.nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers=1,
        x_mean=0,
        bias=True,
        batch_first=True,
        bidirectional=False,
        dropout_type="mloss",
        dropout=0.0,
        static=True
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        self.dropout_type = dropout_type
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.static = static

        if not batch_first:
            raise ValueError(
                "This GRUD implementation expects batch_first=True."
            )

        if num_layers != 1:
            raise ValueError(
                "This implementation currently supports num_layers=1 only."
            )

        if bidirectional:
            raise ValueError(
                "This forecasting implementation does not support bidirectional=True."
            )

        if not isinstance(dropout, numbers.Number) or not 0 <= dropout <= 1:
            raise ValueError(
                "dropout should be a number in range [0, 1]"
            )

        # ------------------------------------------------------------
        # Mean value used by GRU-D when an observation is missing
        # ------------------------------------------------------------

        if not torch.is_tensor(x_mean):
            x_mean = torch.tensor(
                x_mean,
                dtype=torch.float32
            )

        x_mean = x_mean.detach().clone().float()

        if x_mean.numel() == 1 and input_size > 1:
            x_mean = x_mean.repeat(input_size)

        if x_mean.numel() != input_size:
            raise ValueError(
                f"x_mean must contain {input_size} value(s), "
                f"got {x_mean.numel()}."
            )

        self.register_buffer("x_mean", x_mean.reshape(input_size))

        # ------------------------------------------------------------
        # GRU-D decay parameters
        # ------------------------------------------------------------

        self.weight_dg_x = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        self.weight_dg_h = torch.nn.Parameter(
            torch.Tensor(hidden_size)
        )

        # ------------------------------------------------------------
        # Update gate z
        # ------------------------------------------------------------

        self.weight_xz = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        self.weight_hz = torch.nn.Parameter(
            torch.Tensor(hidden_size)
        )

        self.weight_mz = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        # ------------------------------------------------------------
        # Reset gate r
        # ------------------------------------------------------------

        self.weight_xr = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        self.weight_hr = torch.nn.Parameter(
            torch.Tensor(hidden_size)
        )

        self.weight_mr = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        # ------------------------------------------------------------
        # Candidate hidden state
        # ------------------------------------------------------------

        self.weight_xh = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        self.weight_hh = torch.nn.Parameter(
            torch.Tensor(hidden_size)
        )

        self.weight_mh = torch.nn.Parameter(
            torch.Tensor(input_size)
        )

        # ------------------------------------------------------------
        # Forecasting output layer
        #
        # hidden state: [batch, hidden_size]
        # output:       [batch, output_size]
        # ------------------------------------------------------------

        self.weight_hy = torch.nn.Parameter(
            torch.Tensor(output_size, hidden_size)
        )

        # ------------------------------------------------------------
        # Biases
        # ------------------------------------------------------------

        if bias:

            self.bias_dg_x = torch.nn.Parameter(
                torch.Tensor(input_size)
            )

            self.bias_dg_h = torch.nn.Parameter(
                torch.Tensor(hidden_size)
            )

            self.bias_z = torch.nn.Parameter(
                torch.Tensor(hidden_size)
            )

            self.bias_r = torch.nn.Parameter(
                torch.Tensor(hidden_size)
            )

            self.bias_h = torch.nn.Parameter(
                torch.Tensor(hidden_size)
            )

            self.bias_y = torch.nn.Parameter(
                torch.Tensor(output_size)
            )

        else:

            self.register_parameter("bias_dg_x", None)
            self.register_parameter("bias_dg_h", None)
            self.register_parameter("bias_z", None)
            self.register_parameter("bias_r", None)
            self.register_parameter("bias_h", None)
            self.register_parameter("bias_y", None)

        self.reset_parameters()

    # ================================================================
    # Parameter initialization
    # ================================================================

    def reset_parameters(self):

        stdv = 1.0 / np.sqrt(self.hidden_size)

        for parameter in self.parameters():

            if parameter.requires_grad:
                torch.nn.init.uniform_(
                    parameter,
                    -stdv,
                    stdv
                )

    # ================================================================
    # Forward pass
    # ================================================================

    def forward(self, input, dataset_name=None):

        # ------------------------------------------------------------
        # Input
        #
        # X:
        #   [batch, time, features]
        #
        # Mask:
        #   1 = observed
        #   0 = missing
        #
        # Delta:
        #   time since last observation
        # ------------------------------------------------------------

        X = input[0]
        Mask = input[1]
        Delta = input[2]

        if X.ndim != 3:
            raise ValueError(
                f"X must have shape [batch, time, features], "
                f"got {X.shape}"
            )

        if Mask.shape != X.shape:
            raise ValueError(
                f"Mask shape {Mask.shape} does not match "
                f"X shape {X.shape}"
            )

        if Delta.shape != X.shape:
            raise ValueError(
                f"Delta shape {Delta.shape} does not match "
                f"X shape {X.shape}"
            )

        batch_size = X.size(0)
        seq_len = X.size(1)

        # ------------------------------------------------------------
        # Initial hidden state
        #
        # IMPORTANT:
        # hidden dimension is hidden_size, NOT input_size.
        # ------------------------------------------------------------

        h = torch.zeros(
            batch_size,
            self.hidden_size,
            device=X.device,
            dtype=X.dtype
        )

        # ------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------

        w_dg_x = self.weight_dg_x
        w_dg_h = self.weight_dg_h

        w_xz = self.weight_xz
        w_hz = self.weight_hz
        w_mz = self.weight_mz

        w_xr = self.weight_xr
        w_hr = self.weight_hr
        w_mr = self.weight_mr

        w_xh = self.weight_xh
        w_hh = self.weight_hh
        w_mh = self.weight_mh

        b_dg_x = self.bias_dg_x
        b_dg_h = self.bias_dg_h
        b_z = self.bias_z
        b_r = self.bias_r
        b_h = self.bias_h

        # ------------------------------------------------------------
        # Process the sequence one timestep at a time
        # ------------------------------------------------------------

        for t in range(seq_len):

            # --------------------------------------------------------
            # Current timestep
            #
            # [batch, features]
            # --------------------------------------------------------

            x = X[:, t, :]
            m = Mask[:, t, :]
            d = Delta[:, t, :]

            # --------------------------------------------------------
            # Replace NaNs before doing arithmetic.
            #
            # IMPORTANT:
            # 0 * NaN is still NaN in PyTorch.
            #
            # The mask tells GRU-D that this value was missing.
            # --------------------------------------------------------

            x = torch.nan_to_num(
                x,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            # --------------------------------------------------------
            # Input decay gamma_x
            #
            # [batch, input_size]
            # --------------------------------------------------------

            gamma_x = torch.exp(
                -torch.maximum(
                    torch.zeros_like(w_dg_x),
                    d * w_dg_x + b_dg_x
                )
            )

            # --------------------------------------------------------
            # Hidden-state decay gamma_h
            #
            # d:       [batch, input_size]
            # w_dg_h:  [hidden_size]
            #
            # For input_size=1 this broadcasts to:
            # [batch, hidden_size]
            # --------------------------------------------------------

            gamma_h = torch.exp(
                -torch.maximum(
                    torch.zeros_like(w_dg_h),
                    d * w_dg_h + b_dg_h
                )
            )

            # --------------------------------------------------------
            # GRU-D input imputation
            #
            # If observed:
            #       x = x
            #
            # If missing:
            #       x = gamma_x*x + (1-gamma_x)*x_mean
            #
            # Since x was NaN -> 0 above, the missing case effectively
            # becomes:
            #
            #       (1-gamma_x)*x_mean
            # --------------------------------------------------------

            x = (
                m * x
                + (1.0 - m)
                * (
                    gamma_x * x
                    + (1.0 - gamma_x) * self.x_mean
                )
            )

            # --------------------------------------------------------
            # Decay hidden state
            # --------------------------------------------------------

            h = gamma_h * h

            # --------------------------------------------------------
            # Update gate
            # --------------------------------------------------------

            z = torch.sigmoid(
                x * w_xz
                + h * w_hz
                + m * w_mz
                + b_z
            )

            # --------------------------------------------------------
            # Reset gate
            # --------------------------------------------------------

            r = torch.sigmoid(
                x * w_xr
                + h * w_hr
                + m * w_mr
                + b_r
            )

            # --------------------------------------------------------
            # Candidate hidden state
            # --------------------------------------------------------

            h_tilde = torch.tanh(
                x * w_xh
                + (r * h) * w_hh
                + m * w_mh
                + b_h
            )

            # --------------------------------------------------------
            # GRU hidden-state update
            # --------------------------------------------------------

            h = (
                (1.0 - z) * h
                + z * h_tilde
            )

            # --------------------------------------------------------
            # Optional dropout
            # --------------------------------------------------------

            if self.training and self.dropout > 0:

                h = torch.nn.functional.dropout(
                    h,
                    p=self.dropout,
                    training=True
                )

        # ============================================================
        # Direct multi-step forecasting
        #
        # h:
        #   [batch, hidden_size]
        #
        # weight_hy:
        #   [horizon, hidden_size]
        #
        # output:
        #   [batch, horizon]
        #
        # No sigmoid!
        #
        # This is continuous sensor forecasting, so predictions should
        # not be constrained to [0, 1].
        # ============================================================

        output = (
            h @ self.weight_hy.T
            + self.bias_y
        )

        return output

# %%
class GRUDForecast:

    def __init__(
        self,
        lookback,
        horizon,
        hidden_size=16,
        lr=1e-3,
        epochs=1,
        batch_size=64,
        device=None,
        random_state = 42
    ):

        self.lookback = lookback
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = None

    # ================================================================
    # Prepare windows
    # ================================================================

    def _prepare_input(self, windows):

        X = torch.tensor(
            windows["x"],
            dtype=torch.float32
        )

        Mask = torch.tensor(
            windows["mask"],
            dtype=torch.float32
        )

        Delta = torch.tensor(
            windows["delta"],
            dtype=torch.float32
        )

        # ------------------------------------------------------------
        # Input windows are currently:
        #
        # X     [N, lookback]
        # Mask  [N, lookback]
        # Delta [N, lookback]
        #
        # GRU-D expects:
        #
        # [N, lookback, features]
        #
        # ------------------------------------------------------------

        if X.ndim == 2:
            X = X.unsqueeze(-1)

        if Mask.ndim == 2:
            Mask = Mask.unsqueeze(-1)

        if Delta.ndim == 2:
            Delta = Delta.unsqueeze(-1)

        return X, Mask, Delta

    # ================================================================
    # Fit
    # ================================================================

    def fit(self, windows):

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        

        X, Mask, Delta = self._prepare_input(windows)

        y = torch.tensor(
            windows["y"],
            dtype=torch.float32
        )

        # ------------------------------------------------------------
        # Check shapes
        # ------------------------------------------------------------


        if X.shape[1] != self.lookback:
            raise ValueError(
                f"Expected lookback={self.lookback}, "
                f"got {X.shape[1]}"
            )

        if y.shape[1] != self.horizon:
            raise ValueError(
                f"Expected horizon={self.horizon}, "
                f"got {y.shape[1]}"
            )

        # ------------------------------------------------------------
        # Calculate training mean.
        #
        # GRU-D uses this to replace missing observations.
        # ------------------------------------------------------------

        x_mean = torch.nanmean(X, dim=(0, 1))


        # ------------------------------------------------------------
        # Create model
        # ------------------------------------------------------------

        self.model = GRUD(
            input_size=X.shape[-1],
            hidden_size=self.hidden_size,
            output_size=self.horizon,
            num_layers=1,
            x_mean=x_mean,
            batch_first=True
        ).to(self.device)

        # ------------------------------------------------------------
        # Optimizer
        # ------------------------------------------------------------

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.lr
        )

        self.loss_fn = torch.nn.MSELoss()

        # ------------------------------------------------------------
        # Dataset
        # ------------------------------------------------------------

        dataset = torch.utils.data.TensorDataset(
            X,
            Mask,
            Delta,
            y
        )

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False
        )

        # ------------------------------------------------------------
        # Training
        # ------------------------------------------------------------

        self.model.train()

        for epoch in range(self.epochs):

            total_loss = 0.0

            for (
                X_batch,
                Mask_batch,
                Delta_batch,
                y_batch
            ) in loader:

                X_batch = X_batch.to(self.device)
                Mask_batch = Mask_batch.to(self.device)
                Delta_batch = Delta_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()

                prediction = self.model(
                    (
                        X_batch,
                        Mask_batch,
                        Delta_batch
                    )
                )

                # Only calculate loss where the target is observed
                target_mask = ~torch.isnan(y_batch)

                # Replace NaNs temporarily so they don't propagate through subtraction
                y_safe = torch.nan_to_num(
                    y_batch,
                    nan=0.0
                )

                # Squared error
                squared_error = (prediction - y_safe) ** 2

                # Keep only observed target values
                squared_error = squared_error * target_mask.float()

                # Mean over observed target values only
                n_valid = target_mask.sum()

                if n_valid == 0:
                    continue

                loss = squared_error.sum() / n_valid

                loss.backward()

                self.optimizer.step()

                total_loss += loss.item()

            mean_loss = total_loss / len(loader)

        return self

    # ================================================================
    # Predict
    # ================================================================

    def predict(self, windows):

        if self.model is None:
            raise RuntimeError(
                "Model has not been fitted yet."
            )

        self.model.eval()

        X, Mask, Delta = self._prepare_input(windows)

        dataset = torch.utils.data.TensorDataset(
            X,
            Mask,
            Delta
        )

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            generator=generator,
        )

        predictions = []

        with torch.no_grad():

            for (
                X_batch,
                Mask_batch,
                Delta_batch
            ) in loader:

                X_batch = X_batch.to(self.device)
                Mask_batch = Mask_batch.to(self.device)
                Delta_batch = Delta_batch.to(self.device)

                prediction = self.model(
                    (
                        X_batch,
                        Mask_batch,
                        Delta_batch
                    )
                )

                predictions.append(
                    prediction.cpu().numpy()
                )

        return np.concatenate(
            predictions,
            axis=0
        )

    # ================================================================
    # Fit + predict
    # ================================================================

    def fit_predict(self, windows):

        self.fit(windows)

        return self.predict(windows)

# %%



# %%
class DownstreamModeling:
    def __init__(
        self,
        training_data,
        test_data,
        lookbacks=[96, 192, 336, 720],
        horizons=[96, 192, 336, 720],
        no_nans=False,
        no_target_nans=False,
        model_names=None,
        calibration_fraction = 0.2
    ):
        self.test_data = test_data
        self.training_data = training_data
        self.lookbacks = lookbacks
        self.horizons = horizons
        self.column = test_data.columns[-1]
        self.no_nans = no_nans
        self.no_target_nans = no_target_nans
        self.calibration_fraction = calibration_fraction

        # Models to actually use
        if model_names is None:
            model_names = ["naive", "gpr", "xgboost", "grud", "kalman"]

        self.model_names = model_names

        all_training_windows = self.make_windows(
            training_data, self.column
        )
        self.testing_windows = self.make_windows(
            test_data, self.column
        )

        self.training_windows, self.calibration_windows = \
            self.split_calibration(all_training_windows)

        self.models = self.make_models()



    def split_calibration(self, windows):

        training_windows = {}
        calibration_windows = {}

        for key, w in windows.items():

            n = w['x'].shape[0]
            split = int(n * (1 - self.calibration_fraction))

            training_windows[key] = {
                k: v[:split] if isinstance(v, np.ndarray) else v
                for k, v in w.items()
            }

            calibration_windows[key] = {
                k: v[split:] if isinstance(v, np.ndarray) else v
                for k, v in w.items()
            }

        return training_windows, calibration_windows


    def make_models(self):
        models = {}

        for lookback in self.lookbacks:
            for horizon in self.horizons:

                key = f"lookback_{lookback}_horizon_{horizon}"

                models[key] = {}

                if "naive" in self.model_names:
                    models[key]["naive"] = Naive(
                        lookback=lookback,
                        horizon=horizon
                    )

                if "gpr" in self.model_names:
                    models[key]["gpr"] = GPyTorchForecast(
                        lookback=lookback,
                        horizon=horizon
                    )

                if "xgboost" in self.model_names:
                    models[key]["xgboost"] = XGBoost(
                        lookback=lookback,
                        horizon=horizon
                    )

                if "grud" in self.model_names:
                    models[key]["grud"] = GRUDForecast(
                        lookback=lookback,
                        horizon=horizon,
                        epochs=10
                    )

                if "kalman" in self.model_names:
                    models[key]["kalman"] = KalmanForecast(
                        lookback=lookback,
                        horizon=horizon
                    )

        return models

    def make_delta(self, mask):

        delta = np.zeros_like(mask, dtype=np.float32)

        for i in range(mask.shape[0]):
            for t in range(1, mask.shape[1]):

                if mask[i, t] == 1:
                    delta[i, t] = 0
                else:
                    delta[i, t] = delta[i, t - 1] + 1

        return delta


    def make_windows(self, data, column, step=None):
        #Firstly: resampling so that irregular and missing data is accounted for
        #should still keep the iregular places though

        data = data.copy()

        data["ts"] = pd.to_datetime(data["ts"])
        data = data.set_index("ts")

        full_index = pd.date_range(
            start=data.index.min(),
            end=data.index.max(),
            freq=data.index.diff().median()
        )

        data = data.reindex(full_index).reset_index(names = 'ts')

        result = {}

        for lookback in self.lookbacks:
            for horizon in self.horizons:

                step = horizon #non-overlapping windows
                
                values = sliding_window_view(
                    data[column].values,
                    lookback + horizon
                )[::step]

                times = sliding_window_view(
                    data['ts'].values,
                    lookback + horizon
                )[::step]

                partial_results ={
                    'lookback': lookback,
                    'horizon': horizon,
                    'x': values[:, :lookback],
                    'y': values[:, lookback:lookback + horizon],
                    't_x': times[:, :lookback],
                    't_y': times[:, lookback:lookback + horizon],
                    'dt_x': ((times[:, :lookback] - times[:, [0]]) / np.timedelta64(1, 's')).astype(np.float32),
                    'dt_y': ((times[:, lookback:lookback + horizon] - times[:, [0]]) / np.timedelta64(1, 's')).astype(np.float32)
                    #need to also allocate a mask
                    #for models that cant handle nans, we only select windows with no nans present
                    #and this will happen for all other models as well
                }

                if self.no_nans:
                    valid_mask = (~np.isnan(partial_results['x']).any(axis=1) & ~np.isnan(partial_results['y']).any(axis=1))

                    partial_results = {'lookback': lookback,
                    'horizon': horizon,
                    'x': partial_results['x'][valid_mask],
                    'y': partial_results['y'][valid_mask],
                    't_x': partial_results['t_x'][valid_mask],
                    't_y': partial_results['t_y'][valid_mask],
                    'dt_x': partial_results['dt_x'][valid_mask],
                    'dt_y': partial_results['dt_y'][valid_mask]}


                elif (self.no_target_nans and not self.no_nans):
                    valid_mask = (~np.isnan(partial_results['y']).any(axis=1))

                    partial_results = {'lookback': lookback,
                    'horizon': horizon,
                    'x': partial_results['x'][valid_mask],
                    'y': partial_results['y'][valid_mask],
                    't_x': partial_results['t_x'][valid_mask],
                    't_y': partial_results['t_y'][valid_mask],
                    'dt_x': partial_results['dt_x'][valid_mask],
                    'dt_y': partial_results['dt_y'][valid_mask]}


                partial_results['mask'] = (
                    ~np.isnan(partial_results['x'])
                ).astype(np.float32)


                partial_results['delta'] = self.make_delta(
                    partial_results['mask']
                )

                if (partial_results['x'].shape[0] > 0) and (partial_results['y'].shape[0] > 0):
                    result[f"lookback_{lookback}_horizon_{horizon}"] = partial_results

        return result


def conformal_bounds(
    model,
    calibration_windows,
    testing_windows,
    alpha=0.05
):
    # Point predictions on calibration data
    calibration_pred = model.predict(calibration_windows)
    y_cal = calibration_windows["y"]

    # Point predictions on test data
    predictions = model.predict(testing_windows)

    lower = np.full_like(predictions, np.nan, dtype=float)
    upper = np.full_like(predictions, np.nan, dtype=float)

    for h in range(predictions.shape[1]):

        # Calibration points where both prediction and target exist
        valid_cal = (
            np.isfinite(y_cal[:, h]) &
            np.isfinite(calibration_pred[:, h])
        )

        residuals = np.abs(
            y_cal[valid_cal, h] -
            calibration_pred[valid_cal, h]
        )

        if len(residuals) == 0:
            continue

        # Conformal quantile
        n = len(residuals)
        q_level = min(
            np.ceil((n + 1) * (1 - alpha)) / n,
            1.0
        )

        q = np.quantile(residuals, q_level)

        # Apply interval to test predictions
        valid_test = np.isfinite(predictions[:, h])

        lower[valid_test, h] = predictions[valid_test, h] - q
        upper[valid_test, h] = predictions[valid_test, h] + q

    return predictions, lower, upper




class RQ2:

    def __init__(self, training_data, 
                 test_data, 
                 lookbacks = [96, 192, 336, 720], 
                 horizons = [96, 192, 336, 720],
                 keep_results = False):
        self.training_data = training_data
        self.test_data = test_data  
        self.lookbacks = lookbacks
        self.horizons = horizons
        self.keep_results = keep_results

        #self.models = None
        #I doubt that we need to store models

        self.results = {}

    def get_metrics(self, preds, upper, lower, truth, alpha=0.05):

        preds = np.asarray(preds, dtype=float)
        upper = np.asarray(upper, dtype=float)
        lower = np.asarray(lower, dtype=float)
        truth = np.asarray(truth, dtype=float)

        total = truth.size

        # --------------------------------------------------
        # Point prediction metrics
        # --------------------------------------------------

        valid_point = (
            np.isfinite(preds) &
            np.isfinite(truth)
        )

        p = preds[valid_point]
        y = truth[valid_point]

        if len(p) > 0:

            mae = mean_absolute_error(y, p)
            rmse = np.sqrt(mean_squared_error(y, p))
            r2 = r2_score(y, p) if len(y) > 1 else np.nan
            bias = np.mean(p - y)

        else:
            mae = rmse = r2 = bias = np.nan

        # --------------------------------------------------
        # Prediction interval metrics
        # --------------------------------------------------

        valid_interval = (
            np.isfinite(truth) &
            np.isfinite(lower) &
            np.isfinite(upper)
        )

        y_int = truth[valid_interval]
        l_int = lower[valid_interval]
        u_int = upper[valid_interval]

        if len(y_int) > 0:

            covered = (
                (y_int >= l_int) &
                (y_int <= u_int)
            )

            width = u_int - l_int

            score = (
                width
                + (2 / alpha) * np.maximum(l_int - y_int, 0)
                + (2 / alpha) * np.maximum(y_int - u_int, 0)
            )

            picp = np.mean(covered)
            mpiw = np.mean(width)
            winkler = np.mean(score)

            lower_miss = np.mean(y_int < l_int)
            upper_miss = np.mean(y_int > u_int)

        else:
            picp = mpiw = winkler = np.nan
            lower_miss = upper_miss = np.nan

        return {
            "MAE": mae,
            "RMSE": rmse,
            "Bias": bias,
            "R2": r2,

            "PICP": picp,
            "MPIW": mpiw,
            "Winkler_score": winkler,
            "Lower_miss_rate": lower_miss,
            "Upper_miss_rate": upper_miss,

            "N_total": total,
            "N_valid_predictions": len(p),
            "N_valid_intervals": len(y_int),

            "Prediction_rate": len(p) / total if total else np.nan,
            "Interval_rate": len(y_int) / total if total else np.nan,
        }


    def run_experiment(
        self,
        model_names,
        no_nans=False,
        no_target_nans=False,
        real_key=None,
        alpha=0.05,
    ):
        dm = DownstreamModeling(
            self.training_data,
            self.test_data,
            lookbacks=self.lookbacks,
            horizons=self.horizons,
            no_nans=no_nans,
            no_target_nans=no_target_nans,
            model_names=model_names,
        )

        #Need to ensure that there are no target nans when comparing to get metrics
        dm_test = DownstreamModeling(
            self.training_data,
            self.test_data,
            lookbacks=self.lookbacks,
            horizons=self.horizons,
            no_nans=no_nans,
            no_target_nans=True,
            model_names=model_names,
        )

        for lookback in self.lookbacks:
            for horizon in self.horizons:

                key = f"lookback_{lookback}_horizon_{horizon}"

                # Skip combinations without usable windows
                if (
                    key not in dm.training_windows
                    or key not in dm.calibration_windows
                    or key not in dm_test.testing_windows
                ):
                    print(f"Skipping {key}: no valid windows")
                    continue

                # Initialize results only once per combination
                self.results.setdefault(key, {})

                train_windows = dm.training_windows[key]
                calibration_windows = dm.calibration_windows[key]

                test_windows = dm_test.testing_windows[key]

                for model_name, model in dm.models[key].items():

                    model.fit(train_windows)

                    predictions, lower, upper = conformal_bounds(
                        model,
                        calibration_windows,
                        test_windows,
                        alpha=alpha,
                    )

                    #Spørsmålet er om vi trenger å lagre resultatene, eller om vi kan lage metrics direkte
                    #predictions, upper, lower, test_windows["y"]


                    self.results[key][model_name]  = self.get_metrics(predictions, upper, lower, test_windows['y'])

                    if self.keep_results:

                        #note: only test results will be plotted
                        self.results[key][f"{model_name}_t_x"] = test_windows["t_x"]
                        self.results[key][f"{model_name}_t_y"] = test_windows["t_y"]
                        self.results[key][f"{model_name}_x"] = test_windows["x"]
                        self.results[key][f"{model_name}_y"] = test_windows["y"]

                        self.results[key][f"{model_name}_predictions"] = predictions
                        self.results[key][f"{model_name}_lower"] = lower
                        self.results[key][f"{model_name}_upper"] = upper


                    """self.results[key][model_name] = predictions

                    # Store intervals as well
                    self.results[key][f"{model_name}_lower"] = lower
                    self.results[key][f"{model_name}_upper"] = upper

                if real_key is not None:
                    self.results[key][real_key] = test_windows["y"]"""


        return self.results
    
    def RQ2(self):

        # 1. Models that can handle missing values in the input/target
        self.run_experiment(
            model_names=["naive", "kalman"], #grud
            no_nans=False,
            no_target_nans=False,
            real_key="real_nans",
        )

        # 2. Models requiring completely non-missing windows
        """self.run_experiment(
            model_names=["gpr"],
            no_nans=True,
            no_target_nans=False,
            real_key="real_no_nans",
        )"""

        # 3. Models that require non-missing targets
        self.run_experiment(
            model_names=["xgboost"],
            no_nans=False,
            no_target_nans=True,
            real_key="real_no_target_nans",
        )

        return self.results

