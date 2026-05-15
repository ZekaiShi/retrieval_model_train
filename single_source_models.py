import numpy as np


class Adam:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = []
        self.v = []
        self.t = 0

    def _ensure_state(self, params):
        if len(self.m) != len(params):
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads):
        self.t += 1
        self._ensure_state(params)
        lr_t = self.lr * np.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t)

        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)


class MLP:
    def __init__(self, input_dim, hidden_dims, output_dim=1, seed=42):
        rng = np.random.default_rng(seed)
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        self.weights = [rng.normal(0.0, 0.1, size=(dims[i], dims[i + 1])) for i in range(len(dims) - 1)]
        self.biases = [np.zeros((1, dims[i + 1])) for i in range(len(dims) - 1)]

    def _forward(self, x):
        activations = [x]
        preacts = []
        a = x
        for i in range(len(self.weights) - 1):
            z = a @ self.weights[i] + self.biases[i]
            preacts.append(z)
            a = np.maximum(0.0, z)
            activations.append(a)
        z = a @ self.weights[-1] + self.biases[-1]
        preacts.append(z)
        activations.append(z)
        return z, activations, preacts

    def _loss_value_and_grad(self, pred, y, loss_type):
        diff = pred - y
        batch = y.shape[0]
        if loss_type == "l2":
            loss = float(np.mean(diff * diff))
            grad = 2.0 * diff / batch
        else:
            loss = float(np.mean(np.abs(diff)))
            grad = np.sign(diff) / batch
        return loss, grad

    def _backward(self, dloss, activations, preacts):

        grads_w = [None] * len(self.weights)
        grads_b = [None] * len(self.biases)

        da = dloss
        for i in reversed(range(len(self.weights))):
            a_prev = activations[i]
            grads_w[i] = a_prev.T @ da
            grads_b[i] = np.sum(da, axis=0, keepdims=True)

            if i > 0:
                dz = da @ self.weights[i].T
                da = dz * (preacts[i - 1] > 0.0)

        return grads_w, grads_b

    def fit(self, x, y, epochs=50, batch_size=32, lr=0.001, optimizer=None, loss_type="l1", verbose=False):
        n = x.shape[0]
        history = []
        print_every = 10 if verbose else None
        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(n)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                xb = x[batch_idx]
                yb = y[batch_idx]
                pred, activations, preacts = self._forward(xb)
                batch_loss, dloss = self._loss_value_and_grad(pred, yb, loss_type)
                epoch_loss += batch_loss * xb.shape[0]
                seen += xb.shape[0]
                grads_w, grads_b = self._backward(dloss, activations, preacts)
                if optimizer is None:
                    for i in range(len(self.weights)):
                        self.weights[i] -= lr * grads_w[i]
                        self.biases[i] -= lr * grads_b[i]
                else:
                    params = self.weights + self.biases
                    grads = grads_w + grads_b
                    optimizer.step(params, grads)
            history.append(epoch_loss / max(seen, 1))
            if verbose and (epoch == 1 or epoch % print_every == 0 or epoch == epochs):
                print(f"    Epoch {epoch}/{epochs} - Loss: {history[-1]:.4f}")
        return history

    def predict(self, x):
        pred, _, _ = self._forward(x)
        return pred

class CNN:
    def __init__(self, input_dim, hidden_dim=32, num_layers=3, kernel_size=3, dilation_base=2, output_dim=1, seed=42):
        rng = np.random.default_rng(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.dilation_base = dilation_base

        self.weights = []
        self.biases = []
        in_c = 1
        for _ in range(num_layers):
            w = rng.normal(0.0, 0.1, size=(hidden_dim, in_c, kernel_size))
            b = np.zeros((hidden_dim,))
            self.weights.append(w)
            self.biases.append(b)
            in_c = hidden_dim

        self.head_w = rng.normal(0.0, 0.1, size=(hidden_dim, output_dim))
        self.head_b = np.zeros((output_dim,))

    def _conv1d_forward(self, x, w, b, dilation):
        n, c_in, length = x.shape
        c_out, _, k = w.shape
        pad = (k - 1) * dilation // 2
        out = np.zeros((n, c_out, length), dtype=x.dtype)

        for i in range(length):
            for ki in range(k):
                idx = i + (ki - k // 2) * dilation
                if idx < 0 or idx >= length:
                    continue
                out[:, :, i] += x[:, :, idx] @ w[:, :, ki].T

        out += b[None, :, None]
        return out

    def _conv1d_backward(self, x, w, d_out, dilation):
        n, c_in, length = x.shape
        c_out, _, k = w.shape
        d_x = np.zeros_like(x)
        d_w = np.zeros_like(w)
        d_b = np.sum(d_out, axis=(0, 2))

        for i in range(length):
            for ki in range(k):
                idx = i + (ki - k // 2) * dilation
                if idx < 0 or idx >= length:
                    continue
                d_w[:, :, ki] += d_out[:, :, i].T @ x[:, :, idx]
                d_x[:, :, idx] += d_out[:, :, i] @ w[:, :, ki]

        return d_x, d_w, d_b

    def _forward(self, x):
        x = x[:, None, :]
        caches = []
        for i in range(self.num_layers):
            dilation = self.dilation_base ** i
            z = self._conv1d_forward(x, self.weights[i], self.biases[i], dilation)
            a = np.maximum(0.0, z)
            caches.append((x, z, dilation))
            x = a

        pooled = x.mean(axis=2)
        pred = pooled @ self.head_w + self.head_b
        return pred, caches, pooled

    def _loss_value_and_grad(self, pred, y, loss_type):
        diff = pred - y
        batch = y.shape[0]
        if loss_type == "l2":
            loss = float(np.mean(diff * diff))
            grad = 2.0 * diff / batch
        else:
            loss = float(np.mean(np.abs(diff)))
            grad = np.sign(diff) / batch
        return loss, grad

    def _backward(self, d_pred, caches, pooled):
        d_head_w = pooled.T @ d_pred
        d_head_b = np.sum(d_pred, axis=0)
        d_pooled = d_pred @ self.head_w.T

        d_x = d_pooled[:, :, None] / caches[-1][1].shape[2]

        d_weights = [None] * self.num_layers
        d_biases = [None] * self.num_layers

        for i in reversed(range(self.num_layers)):
            x, z, dilation = caches[i]
            d_relu = d_x * (z > 0.0)
            d_x, d_w, d_b = self._conv1d_backward(x, self.weights[i], d_relu, dilation)
            d_weights[i] = d_w
            d_biases[i] = d_b

        return d_weights, d_biases, d_head_w, d_head_b

    def fit(self, x, y, epochs=50, batch_size=32, lr=0.001, optimizer=None, loss_type="l1", verbose=False):
        n = x.shape[0]
        history = []
        print_every = 10 if verbose else None
        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(n)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n, batch_size):
                batch_idx = idx[start:start + batch_size]
                xb = x[batch_idx]
                yb = y[batch_idx]
                pred, caches, pooled = self._forward(xb)
                batch_loss, d_pred = self._loss_value_and_grad(pred, yb, loss_type)
                epoch_loss += batch_loss * xb.shape[0]
                seen += xb.shape[0]
                d_w, d_b, d_hw, d_hb = self._backward(d_pred, caches, pooled)
                if optimizer is None:
                    for i in range(self.num_layers):
                        self.weights[i] -= lr * d_w[i]
                        self.biases[i] -= lr * d_b[i]
                    self.head_w -= lr * d_hw
                    self.head_b -= lr * d_hb
                else:
                    params = self.weights + self.biases + [self.head_w, self.head_b]
                    grads = d_w + d_b + [d_hw, d_hb]
                    optimizer.step(params, grads)
            history.append(epoch_loss / max(seen, 1))
            if verbose and (epoch == 1 or epoch % print_every == 0 or epoch == epochs):
                print(f"    Epoch {epoch}/{epochs} - Loss: {history[-1]:.4f}")
        return history

    def predict(self, x):
        pred, _, _ = self._forward(x)
        return pred


