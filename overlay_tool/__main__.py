import sys

from . import APP_TITLE

if sys.argv[1:] == ["--version"]:
    print(APP_TITLE)
else:
    from .app import main

    main()
