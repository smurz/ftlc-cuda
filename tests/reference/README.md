# Differential test oracle

This directory preserves the pre-port 0.8 Python implementation. Only
tests and independent benchmark validation import it. It is excluded from
the Make build and installation. Do not add this directory to the user's
Python search path.

The native differential tests compare whole PTX modules, including
unoptimized branches and fusion entry points. Keep existing examples and
expected semantics fixed when changing the native compiler. New features
need independent correctness fixtures before they enter any speed score.
