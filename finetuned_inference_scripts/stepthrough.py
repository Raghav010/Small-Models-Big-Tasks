from datasets import load_dataset
import random
import json


datasets = load_dataset("Salesforce/xlam-function-calling-60k", token = "zzz")
data = datasets['train']
print(f'Size of data: {(len(data))}')

def pretty_print_data(sample):
    # Attempt to load and pretty print any JSON strings in the dictionary
    for key, value in sample.items():
        if isinstance(value, str):
            try:
                sample[key] = json.loads(value)
            except json.JSONDecodeError:
                pass
    print(json.dumps(sample, indent=4))

def sample_and_print():
    # Sample 3 random points from the dataset
    sampled_data = random.sample(list(data), 3)
    for j in sampled_data:
        pretty_print_data(j)
        print('-' * 40)

def main():
    while True:
        command = input("Enter 'N' to sample new data or 'q' to quit: ").strip().lower()
        if command == 'n':
            sample_and_print()
        elif command == 'q':
            print("Exiting program.")
            break
        else:
            print("Invalid command. Please enter 'N' or 'q'.")

if __name__ == "__main__":
    main()
