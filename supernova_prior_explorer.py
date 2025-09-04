import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import matplotlib.gridspec as gridspec
from scipy import stats

class SupernovaPriorExplorer:
    def __init__(self):
        # Initialize random seed
        self.current_seed = 42
        # Improved light curve function with proper analytic normalization
        def lc_func(t, b, s, C):
            tm = np.max(t)
            ts = t/tm - 1
            
            # Base log-normal light curve
            base_lc = 1/t * np.exp(-(np.log(t)-b)**2/(2*s**2))
            
            # Polynomial modulation
            poly_mod = (1 + C[0]*ts +
                       C[1]*(2*ts**2-1) +
                       C[2]*(4*ts**3-3*ts) +
                       C[3]*(8*ts**4-8*ts**2+1))
            
            # Analytic normalization: maximum of 1/t * exp(-(log(t)-b)²/(2s²)) occurs at t = exp(b-s²)
            t_peak = np.exp(b - s**2)
            if t_peak > 0:
                # Maximum value of the base log-normal at t_peak
                max_base = (1/t_peak) * np.exp(-(np.log(t_peak)-b)**2/(2*s**2))
                # This simplifies to: max_base = (1/t_peak) * exp(s²/2) = exp(-b+s²) * exp(s²/2) = exp(-b+3s²/2)
                max_base = np.exp(-b + 1.5*s**2)
            else:
                max_base = 1.0
                
            # Normalized light curve (normalize base, then apply polynomial)
            lc_normalized = (base_lc / max_base) * poly_mod
            
            return lc_normalized
        
        self.lc = lc_func
        
        # Time array for plotting
        self.t = np.linspace(0.01, 50, 100)
        
        # Initialize figure and subplots
        self.setup_gui()
        
        # Initial parameter values
        self.update_plots()
        
    def setup_gui(self):
        """Setup the GUI layout with sliders and plots"""
        self.fig = plt.figure(figsize=(18, 14))
        gs = gridspec.GridSpec(5, 4, figure=self.fig, hspace=0.4, wspace=0.3)
        
        # Main light curve plot
        self.ax_lc = self.fig.add_subplot(gs[0:2, 0:2])
        self.ax_lc.set_title('Supernova Light Curves', fontsize=14, fontweight='bold')
        self.ax_lc.set_xlabel('Time')
        self.ax_lc.set_ylabel('Flux')
        self.ax_lc.set_ylim(0, 2)
        
        # Prior distribution plots
        self.ax_b_prior = self.fig.add_subplot(gs[0, 2])
        self.ax_s_prior = self.fig.add_subplot(gs[1, 2])
        
        # C parameter histograms
        self.ax_c0_prior = self.fig.add_subplot(gs[0, 3])
        self.ax_c1_prior = self.fig.add_subplot(gs[1, 3])
        self.ax_c2_prior = self.fig.add_subplot(gs[2, 2])
        self.ax_c3_prior = self.fig.add_subplot(gs[2, 3])
        
        # Slider panel
        self.ax_sliders = self.fig.add_subplot(gs[3:5, 0:4])
        self.ax_sliders.axis('off')
        
        # Create sliders
        self.create_sliders()
        
        # Create buttons
        self.create_buttons()
        
    def create_sliders(self):
        """Create parameter sliders for prior specification"""
        slider_height = 0.022
        slider_width = 0.25
        left_col = 0.05
        right_col = 0.38
        
        # b parameter (Normal distribution) - matching notebook: normal(3.5, 1)
        self.slider_b_mean = Slider(
            plt.axes([left_col, 0.30, slider_width, slider_height]),
            'b μ', 1.0, 5.0, valinit=3.5, valfmt='%.2f'
        )
        self.slider_b_std = Slider(
            plt.axes([right_col, 0.30, slider_width, slider_height]),
            'b σ', 0.1, 2.0, valinit=1.0, valfmt='%.2f'
        )
        
        # s parameter (LogNormal distribution) - matching notebook: lognormal(-0.7, 0.5)
        self.slider_s_logmean = Slider(
            plt.axes([left_col, 0.26, slider_width, slider_height]),
            's log-μ', -2.0, 0.0, valinit=-0.7, valfmt='%.2f'
        )
        self.slider_s_logstd = Slider(
            plt.axes([right_col, 0.26, slider_width, slider_height]),
            's log-σ', 0.1, 1.0, valinit=0.5, valfmt='%.2f'
        )
        
        # C parameters (Normal distributions) - matching notebook: normal((-25,-20,-15,-10), 7)
        self.slider_c0_mean = Slider(
            plt.axes([left_col, 0.22, slider_width, slider_height]),
            'C[0] μ', -40, -10, valinit=-25, valfmt='%.1f'
        )
        self.slider_c0_std = Slider(
            plt.axes([right_col, 0.22, slider_width, slider_height]),
            'C[0] σ', 1, 15, valinit=7, valfmt='%.1f'
        )
        
        self.slider_c1_mean = Slider(
            plt.axes([left_col, 0.18, slider_width, slider_height]),
            'C[1] μ', -35, -5, valinit=-20, valfmt='%.1f'
        )
        self.slider_c1_std = Slider(
            plt.axes([right_col, 0.18, slider_width, slider_height]),
            'C[1] σ', 1, 15, valinit=7, valfmt='%.1f'
        )
        
        self.slider_c2_mean = Slider(
            plt.axes([left_col, 0.14, slider_width, slider_height]),
            'C[2] μ', -30, 0, valinit=-15, valfmt='%.1f'
        )
        self.slider_c2_std = Slider(
            plt.axes([right_col, 0.14, slider_width, slider_height]),
            'C[2] σ', 1, 15, valinit=7, valfmt='%.1f'
        )
        
        self.slider_c3_mean = Slider(
            plt.axes([left_col, 0.10, slider_width, slider_height]),
            'C[3] μ', -25, 5, valinit=-10, valfmt='%.1f'
        )
        self.slider_c3_std = Slider(
            plt.axes([right_col, 0.10, slider_width, slider_height]),
            'C[3] σ', 1, 15, valinit=7, valfmt='%.1f'
        )
        
        # Number of samples slider
        self.slider_n_samples = Slider(
            plt.axes([left_col, 0.06, slider_width, slider_height]),
            'N samples', 5, 100, valinit=20, valfmt='%d'
        )
        
        # Connect sliders to update function
        sliders = [self.slider_b_mean, self.slider_b_std, self.slider_s_logmean, 
                  self.slider_s_logstd, self.slider_c0_mean, self.slider_c0_std,
                  self.slider_c1_mean, self.slider_c1_std, self.slider_c2_mean, 
                  self.slider_c2_std, self.slider_c3_mean, self.slider_c3_std,
                  self.slider_n_samples]
        
        for slider in sliders:
            slider.on_changed(self.update_plots)
    
    def create_buttons(self):
        """Create control buttons"""
        # Reset button
        self.button_reset = Button(
            plt.axes([0.75, 0.05, 0.1, 0.04]),
            'Reset'
        )
        self.button_reset.on_clicked(self.reset_parameters)
        
        # New seed button
        self.button_new_seed = Button(
            plt.axes([0.86, 0.05, 0.12, 0.04]),
            'New Seed'
        )
        self.button_new_seed.on_clicked(self.change_seed_and_replot)
    
    def sample_parameters(self):
        """Sample parameters from current prior distributions"""
        # Set random seed for reproducible samples
        np.random.seed(self.current_seed)
        
        n = int(self.slider_n_samples.val)
        
        # Sample b (Normal)
        b_samples = np.random.normal(self.slider_b_mean.val, self.slider_b_std.val, n)
        
        # Sample s (LogNormal)
        s_samples = np.random.lognormal(self.slider_s_logmean.val, self.slider_s_logstd.val, n)
        
        # Sample C parameters (Normal)
        c0_samples = np.random.normal(self.slider_c0_mean.val, self.slider_c0_std.val, n)
        c1_samples = np.random.normal(self.slider_c1_mean.val, self.slider_c1_std.val, n)
        c2_samples = np.random.normal(self.slider_c2_mean.val, self.slider_c2_std.val, n)
        c3_samples = np.random.normal(self.slider_c3_mean.val, self.slider_c3_std.val, n)
        
        C_samples = np.column_stack([c0_samples, c1_samples, c2_samples, c3_samples])
        
        return b_samples, s_samples, C_samples
    
    def change_seed_and_replot(self, event):
        """Change random seed and replot all visualizations"""
        # Increment seed (or use random seed)
        self.current_seed = np.random.randint(0, 10000)
        # Force replot by calling update_plots
        self.update_plots()
    
    def update_plots(self, val=None):
        """Update all plots when sliders change"""
        # Clear previous plots
        self.ax_lc.clear()
        self.ax_b_prior.clear()
        self.ax_s_prior.clear()
        self.ax_c0_prior.clear()
        self.ax_c1_prior.clear()
        self.ax_c2_prior.clear()
        self.ax_c3_prior.clear()
        
        # Sample parameters
        b_samples, s_samples, C_samples = self.sample_parameters()
        
        # Plot light curves
        self.ax_lc.set_title('Supernova Light Curves', fontsize=14, fontweight='bold')
        self.ax_lc.set_xlabel('Time')
        self.ax_lc.set_ylabel('Flux')
        
        # Plot sample light curves and collect y-values for dynamic scaling
        all_y_values = []
        
        for i in range(len(b_samples)):
            try:
                lc_vals = self.lc(self.t, b_samples[i], s_samples[i], C_samples[i])
                if np.all(np.isfinite(lc_vals)) and np.any(lc_vals > 0):
                    self.ax_lc.plot(self.t, lc_vals, alpha=0.6, linewidth=1)
                    all_y_values.extend(lc_vals[lc_vals > 0])  # Only positive values
            except:
                continue  # Skip invalid parameter combinations
        
        # Plot central light curve using slider central values
        central_b = self.slider_b_mean.val
        central_s = np.exp(self.slider_s_logmean.val)  # Use log-mean directly, not distribution mean
        central_C = [self.slider_c0_mean.val, self.slider_c1_mean.val,
                    self.slider_c2_mean.val, self.slider_c3_mean.val]
        
        try:
            central_lc = self.lc(self.t, central_b, central_s, central_C)
            if np.all(np.isfinite(central_lc)) and np.any(central_lc > 0):
                self.ax_lc.plot(self.t, central_lc, 'r-', linewidth=3, label='Central')
                self.ax_lc.legend()
                all_y_values.extend(central_lc[central_lc > 0])
        except:
            pass
        
        # Improved dynamic y-axis scaling
        if all_y_values:
            all_y_values = np.array(all_y_values)
            y_min = np.min(all_y_values)
            y_max = np.max(all_y_values)
            
            # Handle edge cases
            if y_min == y_max:
                y_range = max(1.0, abs(y_max))
                y_min = y_max - y_range/2
                y_max = y_max + y_range/2
            else:
                y_range = y_max - y_min
                margin = 0.15 * y_range
                y_min = max(0, y_min - margin)  # Don't go below 0
                y_max = y_max + margin
            
            self.ax_lc.set_ylim(y_min, y_max)
        else:
            self.ax_lc.set_ylim(0, 2)  # Fallback
        self.ax_lc.grid(True, alpha=0.3)
        
        # Plot prior distributions
        self.plot_prior_distributions(b_samples, s_samples, C_samples)
        
        # Remove statistics update - values were incorrect
        # self.update_statistics(b_samples, s_samples, C_samples)
        
        self.fig.canvas.draw()
    
    def plot_prior_distributions(self, b_samples, s_samples, C_samples):
        """Plot the prior distributions with central value markers"""
        # b parameter prior
        x_b = np.linspace(self.slider_b_mean.val - 3*self.slider_b_std.val,
                         self.slider_b_mean.val + 3*self.slider_b_std.val, 100)
        y_b = stats.norm.pdf(x_b, self.slider_b_mean.val, self.slider_b_std.val)
        
        self.ax_b_prior.plot(x_b, y_b, 'b-', linewidth=2, label='Prior')
        self.ax_b_prior.hist(b_samples, bins=15, density=True, alpha=0.6, color='lightblue')
        
        # Add red line at central value (mean of normal distribution)
        central_b = self.slider_b_mean.val
        self.ax_b_prior.axvline(central_b, color='red', linewidth=2, linestyle='-',
                               label=f'Central: {central_b:.2f}')
        
        self.ax_b_prior.set_title('b Parameter Prior', fontsize=10)
        self.ax_b_prior.set_xlabel('b', fontsize=9)
        self.ax_b_prior.grid(True, alpha=0.3)
        self.ax_b_prior.legend(fontsize=7)
        
        # s parameter prior
        x_s = np.linspace(0.01, np.percentile(s_samples, 99), 100)
        y_s = stats.lognorm.pdf(x_s, self.slider_s_logstd.val, scale=np.exp(self.slider_s_logmean.val))
        
        self.ax_s_prior.plot(x_s, y_s, 'g-', linewidth=2, label='Prior')
        self.ax_s_prior.hist(s_samples, bins=15, density=True, alpha=0.6, color='lightgreen')
        
        # Add red line at central value (mean of log-normal distribution)
        central_s = np.exp(self.slider_s_logmean.val + self.slider_s_logstd.val**2/2)
        self.ax_s_prior.axvline(central_s, color='red', linewidth=2, linestyle='-',
                               label=f'Central: {central_s:.3f}')
        
        self.ax_s_prior.set_title('s Parameter Prior', fontsize=10)
        self.ax_s_prior.set_xlabel('s', fontsize=9)
        self.ax_s_prior.grid(True, alpha=0.3)
        self.ax_s_prior.legend(fontsize=7)
        
        # C parameter priors
        c_axes = [self.ax_c0_prior, self.ax_c1_prior, self.ax_c2_prior, self.ax_c3_prior]
        c_means = [self.slider_c0_mean.val, self.slider_c1_mean.val,
                   self.slider_c2_mean.val, self.slider_c3_mean.val]
        c_stds = [self.slider_c0_std.val, self.slider_c1_std.val,
                  self.slider_c2_std.val, self.slider_c3_std.val]
        line_colors = ['orange', 'purple', 'brown', 'pink']
        hist_colors = ['moccasin', 'plum', 'wheat', 'mistyrose']
        
        for i, (ax, mean, std, line_color, hist_color) in enumerate(zip(c_axes, c_means, c_stds, line_colors, hist_colors)):
            # Plot theoretical prior
            x_c = np.linspace(mean - 3*std, mean + 3*std, 100)
            y_c = stats.norm.pdf(x_c, mean, std)
            
            ax.plot(x_c, y_c, color=line_color, linewidth=2, label='Prior')
            ax.hist(C_samples[:, i], bins=15, density=True, alpha=0.6, color=hist_color)
            
            # Add red line at central value
            ax.axvline(mean, color='red', linewidth=2, linestyle='-',
                      label=f'Central: {mean:.1f}')
            
            ax.set_title(f'C[{i}] Parameter Prior', fontsize=10)
            ax.set_xlabel(f'C[{i}]', fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
    
    # Removed update_statistics function - values were incorrect sample statistics, not prior parameters
    
    def reset_parameters(self, event):
        """Reset all parameters to notebook central values"""
        # Reset to exact notebook values: b=normal(3.5,1), s=lognormal(-0.7,0.5), C=normal((-25,-20,-15,-10),7)
        self.slider_b_mean.reset()      # Should reset to 3.5
        self.slider_b_std.reset()       # Should reset to 1.0
        self.slider_s_logmean.reset()   # Should reset to -0.7
        self.slider_s_logstd.reset()    # Should reset to 0.5
        self.slider_c0_mean.reset()     # Should reset to -25
        self.slider_c0_std.reset()      # Should reset to 7
        self.slider_c1_mean.reset()     # Should reset to -20
        self.slider_c1_std.reset()      # Should reset to 7
        self.slider_c2_mean.reset()     # Should reset to -15
        self.slider_c2_std.reset()      # Should reset to 7
        self.slider_c3_mean.reset()     # Should reset to -10
        self.slider_c3_std.reset()      # Should reset to 7
        self.slider_n_samples.reset()   # Should reset to 20
    
    # Removed export_prior_code function
    
    def show(self):
        """Display the interactive GUI"""
        plt.show()

# Usage
if __name__ == "__main__":
    explorer = SupernovaPriorExplorer()
    explorer.show()