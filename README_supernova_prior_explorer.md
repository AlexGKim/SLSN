# Supernova Prior Explorer

An interactive GUI tool for determining reasonable priors for supernova light curve parameters b, s, and C.

## Features

- **Interactive Parameter Control**: Sliders for adjusting prior distributions of all parameters
- **Real-time Visualization**: Live updates of supernova light curves as you adjust priors
- **Prior Distribution Plots**: Visual representation of your chosen prior distributions
- **Statistical Summary**: Real-time statistics of sampled parameters
- **Code Export**: Generate ready-to-use prior specifications for Bayesian modeling

## Parameters

- **b**: Peak time parameter (Normal distribution)
- **s**: Width parameter (Log-Normal distribution) 
- **C[0-3]**: Polynomial shape coefficients (Normal distributions)

## Usage

### Prerequisites
```bash
pip install numpy matplotlib scipy
```

### Running the Tool
```python
python supernova_prior_explorer.py
```

### Interface Components

1. **Main Light Curve Plot**: Shows multiple sampled light curves plus the central curve
2. **Prior Distribution Plots**: Displays the b and s parameter priors with histograms
3. **Parameter Sliders**: 
   - b mean/std (Normal distribution)
   - s log-mean/log-std (Log-Normal distribution)
   - C[0-3] mean/std for each coefficient (Normal distributions)
   - Number of samples to generate
4. **Control Buttons**:
   - Reset: Return all parameters to defaults
   - Export Code: Print prior specifications as code
5. **Statistics Panel**: Shows sample statistics for all parameters

### Workflow

1. **Adjust Sliders**: Modify prior parameters using the sliders
2. **Observe Changes**: Watch how light curves change in real-time
3. **Check Distributions**: Verify prior shapes in the distribution plots
4. **Review Statistics**: Check if sample statistics match expectations
5. **Export Results**: Use "Export Code" to get prior specifications for your analysis

### Default Values

The tool starts with reasonable defaults based on supernova physics:
- b: Normal(3.0, 0.75)
- s: LogNormal(-0.7, 0.4)
- C: Normal([-25, -20, -15, -10], [7, 7, 7, 7])

### Output

The "Export Code" button generates:
- Python sampling functions
- Prior parameter specifications
- Stan/PyMC3 compatible prior definitions

## Example Output

```python
# Prior parameters
b_prior_mean = 3.000
b_prior_std = 0.750

s_prior_logmean = -0.700
s_prior_logstd = 0.400

C_prior_means = [-25.0, -20.0, -15.0, -10.0]
C_prior_stds = [7.0, 7.0, 7.0, 7.0]

# For Stan/PyMC3/etc.
# b ~ Normal(3.000, 0.750)
# s ~ LogNormal(-0.700, 0.400)
# C[0] ~ Normal(-25.0, 7.0)
# C[1] ~ Normal(-20.0, 7.0)
# C[2] ~ Normal(-15.0, 7.0)
# C[3] ~ Normal(-10.0, 7.0)
```

## Tips for Prior Selection

1. **Physical Constraints**: Ensure s > 0 (handled by log-normal)
2. **Light Curve Shape**: Adjust C parameters to control polynomial modulation
3. **Sample Size**: Use 20-50 samples for good visualization without clutter
4. **Convergence**: Check that sample statistics match your intended priors
5. **Reasonableness**: Verify light curves look physically plausible

## Integration with Bayesian Models

The exported priors can be directly used in:
- Stan models
- PyMC3/PyMC4
- NumPyro
- TensorFlow Probability
- Any Bayesian inference framework

This tool helps bridge the gap between domain knowledge and statistical modeling by providing an intuitive interface for prior specification.