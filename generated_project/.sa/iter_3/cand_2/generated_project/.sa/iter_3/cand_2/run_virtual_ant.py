import sys
from michael_ant.run import main

if __name__ == '__main__':
    # forward args to package runner
    sys.exit(main(sys.argv[1:]))
