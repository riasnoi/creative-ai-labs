def kappa(a, b):
    if not isinstance(a, list) or not isinstance(b, list):
        raise ValueError("a и b должны быть списками")
    if not a or len(a) != len(b):
        raise ValueError("Списки должны быть непустыми и одинаковой длины")
    if any(type(x) is not int or x not in (0, 1) for x in a + b):
        raise ValueError("Элементы списков должны быть целыми числами 0 или 1")

    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n

    a1 = sum(a)
    b1 = sum(b)
    a0 = n - a1
    b0 = n - b1

    pe = (a0 * b0 + a1 * b1) / n**2
    k = (po - pe) / (1 - pe) if pe != 1 else None

    return po, pe, k
