#!/bin/bash

# Initialize an empty array to store failed packages
failed_packages=()

# Loop through each line in requirements.txt
while read requirement; do
    if python -m pip install "$requirement"; then
        echo "$requirement installed successfully."
    else
        echo "Failed to install $requirement, skipping..."
        # Add the failed package to the array
        failed_packages+=("$requirement")
    fi
done < requirements.txt

# After installation, check if there were any failures
if [ ${#failed_packages[@]} -eq 0 ]; then
    echo "All packages installed successfully!"
else
    echo "The following packages failed to install:"
    for package in "${failed_packages[@]}"; do
        echo "$package"
    done
fi
