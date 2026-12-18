"""Open the measured-motion USD timeline with physics disabled."""
import argparse
from pathlib import Path


from envs.common.playback import prepare_view as prepare


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("episode",type=Path)
    p.add_argument("--overview",action="store_true");args=p.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp({"headless":False,"width":1280,"height":800})
    try:
        timeline = prepare(args.episode, args.overview)
        for _ in range(10):app.update()
        timeline.set_looping(True);timeline.play()
        while app.is_running():app.update()
    finally:app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__=="__main__":main()
