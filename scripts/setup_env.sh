#!/bin/bash
set -e

# --- System dependencies ---

# Detect OS
OS="$(uname -s)"

if [[ "$OS" == "Darwin" ]]; then
    echo "Detected macOS."
    # Install Homebrew if not present
    if ! command -v brew &>/dev/null; then
        echo "Homebrew not found. Installing Homebrew..."
        /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    fi
    echo "Installing system libraries (mujoco, glfw, python, etc.)..."
    brew install glfw python3
elif [[ "$OS" == "Linux" ]]; then
    echo "Detected Linux. Installing system libraries..."
    sudo apt-get update -qq
    sudo apt-get install -y libosmesa6-dev libgl1-mesa-glx libglfw3 ffmpeg python3 python3-pip
else
    echo "Unsupported OS: $OS"
    exit 1
fi

# --- Pixi (Python env manager) ---
if ! command -v pixi &>/dev/null; then
    echo "Pixi not found. Installing Pixi..."
    curl -fsSL https://pixi.sh/install.sh | bash
    export PATH="$HOME/.pixi/bin:$PATH"
fi

# --- Python dependencies ---
echo "Adding required Python dependencies to Pixi environment..."
pixi add mujoco dm_control mediapy matplotlib robot_descriptions

# --- Done ---
echo "\n✅ Environment setup complete!"
echo "To activate your environment, run:"
echo "    pixi shell"
echo "To run the simulation:"
echo "    pixi run simulate" 