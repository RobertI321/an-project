# How many networks fit into one GPU call?  Run on a GPU node:  python benchmark.py
# Simplified copy of our model (same sizes: 3 layers x 256, Adam), random data (only shapes matter).
import os, time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"   # so memory numbers show real use
import jax, jax.numpy as jnp, optax

SIZES = [16, 32, 48, 64, 96, 128, 192]   # networks per call to try
STEPS, BATCH = 400, 32                   # 400 steps x 32 images = 12,800 images

# 1. Data: put it on the GPU once
key = jax.random.PRNGKey(0)
x = jax.random.normal(key, (50_000, 784))
y = jax.random.randint(key, (50_000,), 0, 10)
x_val = x[:20_000]                       # stands in for val + test (10k + 10k)
y_val = y[:20_000]

# 2. One network
def init(key):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {"W1": jax.random.normal(k1, (784, 256)) * 0.05, "W2": jax.random.normal(k2, (256, 256)) * 0.06,
            "W3": jax.random.normal(k3, (256, 256)) * 0.06, "Wo": jax.random.normal(k4, (256, 10)) * 0.06}

def forward(p, images):
    h = jax.nn.relu(images @ p["W1"])
    h = jax.nn.relu(h @ p["W2"])
    h = jax.nn.relu(h @ p["W3"])
    return h @ p["Wo"]

def loss(p, images, labels):
    return optax.softmax_cross_entropy_with_integer_labels(forward(p, images), labels).mean()

opt = optax.adam(1e-3)

def train_net(key, batches):
    def step(carry, idx):                # one batch
        p, s = carry
        grads = jax.grad(loss)(p, x[idx], y[idx])
        updates, s = opt.update(grads, s, p)
        return (optax.apply_updates(p, updates), s), None
    p = init(key)
    (p, _), _ = jax.lax.scan(step, (p, opt.init(p)), batches)
    return jnp.mean(jnp.argmax(forward(p, x_val), axis=1) == y_val)   # the accuracy check

# 3. Many networks: different keys (0), same batches (None)
train_many = jax.jit(jax.vmap(train_net, in_axes=(0, None)))
batches = jax.random.randint(key, (STEPS, BATCH), 0, 50_000)

# 4. Try bigger and bigger groups
for n in SIZES:
    keys = jax.random.split(key, n)
    try:
        train_many(keys, batches).block_until_ready()          # 1st call: compile
        t = time.time()
        train_many(keys, batches).block_until_ready()          # 2nd call: real time
        dt = time.time() - t
    except Exception as e:
        print(n, "networks: out of memory"); break
    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use", 0) / 1e9
    print(f"{n:4d} networks: {dt:5.2f} s, {dt / n * 1000:5.1f} ms per network, peak {peak:.1f} GB")
