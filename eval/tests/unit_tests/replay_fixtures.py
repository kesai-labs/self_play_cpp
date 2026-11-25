"""Directory listings shared by the tidy tests."""


def relative_tree(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))
