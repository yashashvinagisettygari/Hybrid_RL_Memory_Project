from collections import deque

def fifo(pages, capacity):
    memory = deque()
    faults = 0

    for page in pages:
        if page not in memory:
            faults += 1
            if len(memory) == capacity:
                memory.popleft()
            memory.append(page)

    return faults

def lru(pages, capacity):
    memory = []
    faults = 0

    for page in pages:
        if page not in memory:
            faults += 1
            if len(memory) == capacity:
                memory.pop(0)
        else:
            memory.remove(page)

        memory.append(page)

    return faults