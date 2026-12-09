AGED = 65536


def order(view):
    positions = list(range(len(view)))
    if len(view) < 2 or not any(row[1] for row in view):
        return positions
    aged = [i for i in positions if view[i][2] >= AGED]
    fresh = sorted((i for i in positions if view[i][2] < AGED), key=lambda i: (view[i][0], i))
    return aged + fresh
