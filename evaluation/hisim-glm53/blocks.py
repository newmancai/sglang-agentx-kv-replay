import hashlib
BLOCK=64
MASK=(1<<64)-1
def block_tokens(tree, block):
    # Same deterministic anonymous token namespace as the reference server.
    seed = int.from_bytes(
        hashlib.blake2b(tree.encode(), digest_size=8).digest(), "little"
    )
    x = (seed + block * 0x9E3779B97F4A7C15) & MASK
    values = []
    for _ in range(BLOCK):
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
        x ^= x >> 31
        values.append(1000 + x % 30000)
    return tuple(values)
