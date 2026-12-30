import runpy, sys
sys.argv = ["up.py", "real", "tless_25", "tless_09", "tless_27", "tless_29"]
runpy.run_path(str(__import__("pathlib").Path(__file__).with_name("up.py")), run_name="__main__")
