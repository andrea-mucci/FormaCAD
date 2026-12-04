"""Gen-12 reviewed design conversation with optional learned correction ordering."""

from . import chat11


def run(state, root, read=input, write=print):
    return chat11.run(state, root, read, write, mode="gen12")


if __name__ == "__main__":
    chat11.main(mode="gen12")
