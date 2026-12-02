#!/bin/bash

# Install dependencies for the spacecraft optimization project

# Check that the virtual environment is active
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Error: Activate your Python virtual environment first."
    exit 1
fi

# Update pip
python -m pip install --upgrade pip

# Numerical computation
python -m pip install numpy scipy

# Optimization
python -m pip install cvxpy clarabel

# Visualization
python -m pip install matplotlib

# Verify installation
python -c "import numpy, scipy, cvxpy, clarabel, matplotlib; print('All packages installed successfully!')"
