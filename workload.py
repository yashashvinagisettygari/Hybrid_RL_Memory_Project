import random

def generate_random_workload(length, page_range):
    return [random.randint(0, page_range-1) for _ in range(length)]

def generate_locality_workload(length, page_range, locality_size=3):
    workload = []
    base = random.randint(0, page_range - locality_size)

    for _ in range(length):
        if random.random() < 0.8:
            workload.append(random.randint(base, base + locality_size - 1))
        else:
            workload.append(random.randint(0, page_range - 1))

    return workload