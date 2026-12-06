from training.constants.settings import RAW_DATA
from training.ingest.ingest_fit_file import ingest


def main():
    for f in sorted(RAW_DATA.glob("*.fit")):
        ingest(f)


if __name__ == "__main__":
    main()
