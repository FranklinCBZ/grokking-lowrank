import torch

def make_dataset(p: int = 97, op: str = "add"):
    """
    Generates all (a, b) pairs for modular arithmetic mod p.
    Sequence format: [a, op_token, b, eq_token] -> target c.
    Vocab size = p + 2 (0..p-1: numbers, p: op, p+1: '=').
    """
    op_token = p
    eq_token = p + 1

    a_list, b_list, c_list = [], [], []
    for a in range(p):
        for b in range(p):
            if op == "add":
                c = (a + b) % p
            elif op == "sub":
                c = (a - b) % p
            elif op == "mul":
                c = (a * b) % p
            elif op == "div":
                if b == 0:
                    continue
                c = (a * pow(b, -1, p)) % p
            elif op == "sq_sum":
                c = (a * a + b * b) % p
            elif op == "cube_add":
                c = (a * a * a + a * b) % p
            else:
                raise ValueError(f"Unknown operation: {op}")

            a_list.append(a)
            b_list.append(b)
            c_list.append(c)

    x = torch.tensor(
        [[a, op_token, b, eq_token] for a, b in zip(a_list, b_list)],
        dtype=torch.long,
    )
    y = torch.tensor(c_list, dtype=torch.long)
    return x, y


def split_dataset(x: torch.Tensor, y: torch.Tensor, frac: float = 0.3, split_seed: int = 42):
    """
    Splits dataset into train (frac), val (half of remaining), and test (half of remaining).
    """
    n = len(x)
    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(n, generator=g)

    n_train = int(n * frac)
    n_rem = n - n_train
    n_val = n_rem // 2

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    return (
        (x[train_idx], y[train_idx]),
        (x[val_idx], y[val_idx]),
        (x[test_idx], y[test_idx]),
    )