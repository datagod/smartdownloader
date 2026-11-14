"""Launch Smart Downloader."""

from smartdownloader.windows import hide_console_windows

hide_console_windows()

from smartdownloader.gui import main

if __name__ == "__main__":
    main()
