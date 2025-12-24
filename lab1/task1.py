def neuron(x1, x2, w1, w2, b):
    u = x1 * w1 + x2 * w2 + b
    return 1 if u >= 0 else 0


def OR(x1, x2):
    return neuron(x1, x2, 1, 1, -0.5)


def AND(x1, x2):
    return neuron(x1, x2, 1, 1, -1.5)


def XOR(x1, x2):
    or_result = OR(x1, x2)
    and_result = AND(x1, x2)
    xor_result = or_result and not and_result
    
    print(f"x1 = {x1}, x2 = {x2}")
    print(f"Нейрон OR  -> {or_result}")
    print(f"Нейрон AND -> {and_result}")
    print(f"XOR = OR AND NOT(AND) -> {xor_result}")

    return xor_result

try:
    x1 = int(input("Введіть x1 (0 або 1): "))
    x2 = int(input("Введіть x2 (0 або 1): "))

    if x1 not in [0, 1] or x2 not in [0, 1]:
        raise ValueError

    result = XOR(x1, x2)
    print(f"Результат XOR({x1}, {x2}) = {result}")

except ValueError:
    print("Помилка: потрібно вводити тільки 0 або 1")
