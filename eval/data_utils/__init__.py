# Not in the reference, where data_utils is a namespace package (a folder without this file). A namespace package
# spans every folder of that name that Python can find, and where the reference is installed in editable mode (its
# .venv) that includes the reference checkout's data_utils: a module missing here would then be taken from there
# without an error (eval/tests/spc/test_eval_only_copy.py). With this file the package is this folder alone.
