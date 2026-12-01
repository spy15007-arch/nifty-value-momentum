from scanner.core.scanner import run
from scanner.core.early_radar import append_early_radar
from scanner.core.breakout_ignition import append_breakout_stages


if __name__ == "__main__":
    run()
    append_early_radar()
    append_breakout_stages()
