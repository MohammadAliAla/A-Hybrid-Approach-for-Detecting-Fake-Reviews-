"""Compare the same architecture with each component removed on fixed splits."""
from train_production_model import main, VARIANTS

if __name__ == "__main__":
    main(default_models=VARIANTS)
