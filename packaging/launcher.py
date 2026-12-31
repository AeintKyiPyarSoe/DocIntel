"""Start of the Windows app. A double click opens the web app; with arguments it is the same command line as `docintel`."""
import multiprocessing
import sys
import traceback

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from docintel.__main__ import main
    if len(sys.argv) > 1:
        sys.exit(main())
    print("DocIntel is starting. Keep this window open while you use it, and close it to stop.\n")
    try:
        code = main(["serve", "--open"])
    except KeyboardInterrupt:
        code = 0
    except BaseException:                    # also SystemExit, which the web server raises when it cannot start
        traceback.print_exc()
        code = 1
    if code:                                 # otherwise the window would close before the message can be read
        input("\nPress Enter to close this window.")
    sys.exit(code)
