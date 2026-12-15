"""Student 4: Ring All-Reduce."""


def synchronize_gradients(model, rank, world_size):
    """Average gradients in place and return communication time in seconds."""
    # TODO: Find the two ring neighbors and split gradients into chunks.
    # TODO: Reduce-scatter the chunks, then divide by world_size.
    # TODO: All-gather the averaged chunks and copy them back to model gradients.
    raise NotImplementedError("Ring All-Reduce is not implemented yet.")
