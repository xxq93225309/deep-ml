import torch

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    optimizer.zero_grad()
    loss = 0
    for x, y in micro_batches:
        out = model(x)
        l = criterion(out, y) / len(micro_batches)
        l.backward()
        loss += l.item()
    optimizer.step()
    return loss