import argparse
import logging


def set_logging():
	parser = argparse.ArgumentParser()
	log_c = ["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"]
	parser.add_argument("--log", default="INFO", help="Set the log level")
	args = parser.parse_args()

	if isinstance(args.log, str):
		assert args.log.upper() in log_c, "Invalid log level"

		ll = args.log.upper()
	elif isinstance(args.log, int):
		assert args.log >= 0 and args.log < len(log_c), "Invalid log level"
		ll = log_c[args.log]

	else:
		raise ValueError("Invalid log level")

	loglevel = getattr(logging, ll, None)

	logging.basicConfig(format='%(levelname)s:%(message)s',level=loglevel)