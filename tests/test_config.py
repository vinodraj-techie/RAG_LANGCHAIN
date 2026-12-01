
from src.config import (
    TOP_K,
    CANDIDATE_K,
    MAX_QUESTION_LENGTH,
    validate_config
)


def main():

    validate_config()

    print("\nConfiguration:")
    print("TOP_K:", TOP_K)
    print("CANDIDATE_K:", CANDIDATE_K)
    print("MAX_QUESTION_LENGTH:", MAX_QUESTION_LENGTH)

    print("\nAll configuration tests passed!")


if __name__ == "__main__":
    main()
