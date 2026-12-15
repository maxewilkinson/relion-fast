/***************************************************************************
 *
 * Simple line-chart plot widget for RELION GUI
 *
 ***************************************************************************/

#include "src/gui_plot_widget.h"
#include "src/metadata_table.h"
#include "src/filename.h"
#include <FL/fl_draw.H>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <iomanip>

// Distinct colors for up to 20 series
static const unsigned char series_colors[][3] = {
	{31, 119, 180},   // blue
	{255, 127, 14},   // orange
	{44, 160, 44},    // green
	{214, 39, 40},    // red
	{148, 103, 189},  // purple
	{140, 86, 75},    // brown
	{227, 119, 194},  // pink
	{127, 127, 127},  // gray
	{188, 189, 34},   // olive
	{23, 190, 207},   // cyan
	{174, 199, 232},  // light blue
	{255, 187, 120},  // light orange
	{152, 223, 138},  // light green
	{255, 152, 150},  // light red
	{197, 176, 213},  // light purple
	{196, 156, 148},  // light brown
	{247, 182, 210},  // light pink
	{199, 199, 199},  // light gray
	{219, 219, 141},  // light olive
	{158, 218, 229},  // light cyan
};
static const int n_colors = 20;

// ======== PlotWidget ========

PlotWidget::PlotWidget(int X, int Y, int W, int H, const char* title)
	: Fl_Widget(X, Y, W, H, title), invert_y(false)
{
}

void PlotWidget::clear()
{
	series.clear();
	x_label.clear();
	y_label.clear();
	plot_title.clear();
	invert_y = false;
}

void PlotWidget::addSeries(const PlotSeries& s)
{
	series.push_back(s);
}

void PlotWidget::setAxisLabels(const std::string& xl, const std::string& yl)
{
	x_label = xl;
	y_label = yl;
}

void PlotWidget::setTitle(const std::string& title)
{
	plot_title = title;
}

static std::string formatTick(double val)
{
	std::ostringstream oss;
	if (std::abs(val) >= 100)
		oss << std::fixed << std::setprecision(0) << val;
	else if (std::abs(val) >= 1)
		oss << std::fixed << std::setprecision(1) << val;
	else
		oss << std::fixed << std::setprecision(2) << val;
	return oss.str();
}

// Compute a "nice" tick step for the given range
static double niceStep(double range, int max_ticks)
{
	if (range <= 0) return 1.0;
	double rough = range / max_ticks;
	double pow10 = std::pow(10.0, std::floor(std::log10(rough)));
	double frac = rough / pow10;
	double nice;
	if (frac <= 1.5)      nice = 1.0;
	else if (frac <= 3.5)  nice = 2.0;
	else if (frac <= 7.5)  nice = 5.0;
	else                   nice = 10.0;
	return nice * pow10;
}

int PlotWidget::dataToScreenX(double val, double vmin, double vmax)
{
	if (vmax <= vmin) return x() + margin_left;
	double frac = (val - vmin) / (vmax - vmin);
	return x() + margin_left + (int)(frac * (w() - margin_left - margin_right));
}

int PlotWidget::dataToScreenY(double val, double vmin, double vmax)
{
	if (vmax <= vmin) return y() + margin_top;
	double frac = (val - vmin) / (vmax - vmin);
	if (invert_y) frac = 1.0 - frac;
	// Screen Y is top-down, data Y is bottom-up
	return y() + margin_top + (int)((1.0 - frac) * (h() - margin_top - margin_bottom));
}

void PlotWidget::drawAxes(double xmin, double xmax, double ymin, double ymax)
{
	int px = x() + margin_left;
	int py = y() + margin_top;
	int pw = w() - margin_left - margin_right;
	int ph = h() - margin_top - margin_bottom;

	fl_color(FL_BLACK);
	fl_line_style(FL_SOLID, 1);
	// X axis
	fl_line(px, py + ph, px + pw, py + ph);
	// Y axis
	fl_line(px, py, px, py + ph);

	fl_font(FL_COURIER, 10);

	// X ticks
	double xstep = niceStep(xmax - xmin, 10);
	double x0 = std::ceil(xmin / xstep) * xstep;
	for (double v = x0; v <= xmax + xstep * 0.01; v += xstep)
	{
		int sx = dataToScreenX(v, xmin, xmax);
		fl_line(sx, py + ph, sx, py + ph + 4);
		std::string label = formatTick(v);
		fl_draw(label.c_str(), sx - 10, py + ph + 15);
	}

	// Y ticks
	double ystep = niceStep(ymax - ymin, 8);
	double y0 = std::ceil(ymin / ystep) * ystep;
	for (double v = y0; v <= ymax + ystep * 0.01; v += ystep)
	{
		int sy = dataToScreenY(v, ymin, ymax);
		fl_line(px - 4, sy, px, sy);
		std::string label = formatTick(v);
		fl_draw(label.c_str(), px - 55, sy + 4);
	}

	// Axis labels
	fl_font(FL_COURIER, 12);
	if (!x_label.empty())
		fl_draw(x_label.c_str(), px + pw / 2 - (int)(x_label.size() * 3), py + ph + 35);
	if (!y_label.empty())
	{
		// Draw Y label vertically would be complex; just draw horizontally at top-left
		fl_draw(y_label.c_str(), px - 5, py - 8);
	}
}

void PlotWidget::drawGrid(double xmin, double xmax, double ymin, double ymax)
{
	int px = x() + margin_left;
	int py = y() + margin_top;
	int pw = w() - margin_left - margin_right;
	int ph = h() - margin_top - margin_bottom;

	fl_color(220, 220, 220);
	fl_line_style(FL_DOT, 0);

	double ystep = niceStep(ymax - ymin, 8);
	double y0 = std::ceil(ymin / ystep) * ystep;
	for (double v = y0; v <= ymax + ystep * 0.01; v += ystep)
	{
		int sy = dataToScreenY(v, ymin, ymax);
		fl_line(px + 1, sy, px + pw, sy);
	}

	double xstep = niceStep(xmax - xmin, 10);
	double x0 = std::ceil(xmin / xstep) * xstep;
	for (double v = x0; v <= xmax + xstep * 0.01; v += xstep)
	{
		int sx = dataToScreenX(v, xmin, xmax);
		fl_line(sx, py, sx, py + ph - 1);
	}

	fl_line_style(FL_SOLID, 0);
}

void PlotWidget::drawSeries(const PlotSeries& s, double xmin, double xmax, double ymin, double ymax)
{
	if (s.x.size() < 2) return;

	fl_color(s.r, s.g, s.b);
	fl_line_style(FL_SOLID, 2);

	for (size_t i = 1; i < s.x.size(); i++)
	{
		int x1 = dataToScreenX(s.x[i-1], xmin, xmax);
		int y1 = dataToScreenY(s.y[i-1], ymin, ymax);
		int x2 = dataToScreenX(s.x[i], xmin, xmax);
		int y2 = dataToScreenY(s.y[i], ymin, ymax);
		fl_line(x1, y1, x2, y2);
	}

	// Draw data points
	for (size_t i = 0; i < s.x.size(); i++)
	{
		int sx = dataToScreenX(s.x[i], xmin, xmax);
		int sy = dataToScreenY(s.y[i], ymin, ymax);
		fl_rectf(sx - 2, sy - 2, 5, 5);
	}

	fl_line_style(FL_SOLID, 0);
}

void PlotWidget::drawLegend()
{
	if (series.size() <= 1) return;

	fl_font(FL_COURIER, 11);
	int lx = x() + margin_left + 10;
	int ly = y() + margin_top + 15;

	for (size_t i = 0; i < series.size(); i++)
	{
		fl_color(series[i].r, series[i].g, series[i].b);
		fl_line_style(FL_SOLID, 2);
		fl_line(lx, ly, lx + legend_line_len, ly);
		fl_line_style(FL_SOLID, 0);
		fl_color(FL_BLACK);
		fl_draw(series[i].label.c_str(), lx + legend_line_len + 5, ly + 4);
		ly += 16;
	}
}

void PlotWidget::draw()
{
	// Background
	fl_color(FL_WHITE);
	fl_rectf(x(), y(), w(), h());

	if (series.empty()) return;

	// Compute data bounds
	double xmin = 1e30, xmax = -1e30, ymin = 1e30, ymax = -1e30;
	for (size_t s = 0; s < series.size(); s++)
	{
		for (size_t i = 0; i < series[s].x.size(); i++)
		{
			xmin = std::min(xmin, series[s].x[i]);
			xmax = std::max(xmax, series[s].x[i]);
		}
		for (size_t i = 0; i < series[s].y.size(); i++)
		{
			ymin = std::min(ymin, series[s].y[i]);
			ymax = std::max(ymax, series[s].y[i]);
		}
	}

	// Add padding
	double xpad = (xmax - xmin) * 0.05;
	double ypad = (ymax - ymin) * 0.08;
	if (xpad < 0.5) xpad = 0.5;
	if (ypad < 0.01) ypad = std::max(0.1, ymax * 0.05);
	xmin -= xpad; xmax += xpad;
	ymin -= ypad; ymax += ypad;
	if (ymin > 0 && ymin - ypad < 0) ymin = 0;

	// Title
	if (!plot_title.empty())
	{
		fl_font(FL_COURIER_BOLD, 14);
		fl_color(FL_BLACK);
		fl_draw(plot_title.c_str(), x() + w() / 2 - (int)(plot_title.size() * 4), y() + 20);
	}

	drawGrid(xmin, xmax, ymin, ymax);
	drawAxes(xmin, xmax, ymin, ymax);

	// Clip to plot area
	fl_push_clip(x() + margin_left, y() + margin_top,
	             w() - margin_left - margin_right, h() - margin_top - margin_bottom);
	for (size_t s = 0; s < series.size(); s++)
		drawSeries(series[s], xmin, xmax, ymin, ymax);
	fl_pop_clip();

	drawLegend();
}

// ======== PlotWindow ========

PlotWindow::PlotWindow(int w, int h, const char* title)
	: Fl_Window(w, h, title)
{
	plot = new PlotWidget(0, 0, w, h);
	end();
	resizable(plot);
}

bool PlotWindow::loadJobData(const std::string& job_dir)
{
	// Try auto-refine first (has _half1_model.star files)
	if (loadAutoRefineData(job_dir))
		return true;

	// Try classification (has _it???_model.star without halves)
	if (loadClassificationData(job_dir))
		return true;

	return false;
}

bool PlotWindow::loadAutoRefineData(const std::string& job_dir)
{
	plot->clear();

	PlotSeries res_series;
	res_series.label = "Resolution (FSC=0.5)";
	res_series.r = series_colors[0][0];
	res_series.g = series_colors[0][1];
	res_series.b = series_colors[0][2];

	PlotSeries fsc143_series;
	fsc143_series.label = "Resolution (FSC=0.143)";
	fsc143_series.r = series_colors[1][0];
	fsc143_series.g = series_colors[1][1];
	fsc143_series.b = series_colors[1][2];

	bool found_any = false;
	bool has_fsc143 = false;

	for (int it = 1; it <= 999; it++)
	{
		// Only look for _half1_model.star (auto-refine and gradient refinement)
		// Class2D/3D only have _model.star and are handled by loadClassificationData
		std::ostringstream oss;
		oss << job_dir << "run_it" << std::setw(3) << std::setfill('0') << it << "_half1_model.star";
		std::string fn_use = oss.str();

		if (!std::ifstream(fn_use).good())
		{
			if (found_any) break; // no more iterations
			continue;
		}

		try
		{
			MetaDataTable MD;
			MD.read(fn_use, "model_general");

			RFLOAT current_resolution = 999.;
			if (MD.getValue(EMDL_MLMODEL_CURRENT_RESOLUTION, current_resolution))
			{
				// Value in star file is already in Angstroms (ml_model.cpp writes 1/current_resolution)
				if (current_resolution > 0 && current_resolution < 999.)
				{
					res_series.x.push_back(it);
					res_series.y.push_back(current_resolution);
					found_any = true;
				}
			}

			// Try to get FSC at 0.143 from the FSC curve in model_class_1
			MetaDataTable MD_fsc;
			MD_fsc.read(fn_use, "model_class_1");
			if (MD_fsc.numberOfObjects() > 0)
			{
				// Read resolution (Angstrom) and FSC per shell
				std::vector<RFLOAT> fsc_vals, res_vals;
				FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD_fsc)
				{
					RFLOAT fsc_val, res_a;
					if (MD_fsc.getValue(EMDL_MLMODEL_FSC_HALVES_REF, fsc_val) &&
					    MD_fsc.getValue(EMDL_RESOLUTION_ANGSTROM, res_a))
					{
						fsc_vals.push_back(fsc_val);
						res_vals.push_back(res_a);
					}
				}

				for (int i = 1; i < (int)fsc_vals.size(); i++)
				{
					if (fsc_vals[i] < 0.143)
					{
						fsc143_series.x.push_back(it);
						fsc143_series.y.push_back(res_vals[i]);
						has_fsc143 = true;
						break;
					}
				}
			}
		}
		catch (...) { continue; }
	}

	if (!found_any) return false;

	plot->addSeries(res_series);
	if (has_fsc143)
		plot->addSeries(fsc143_series);

	plot->setTitle("Auto-refine convergence");
	plot->setAxisLabels("Iteration", "Resolution (A)");
	plot->setInvertY(true); // lower resolution = better

	plot->redraw();
	return true;
}

bool PlotWindow::loadClassificationData(const std::string& job_dir)
{
	plot->clear();

	// First pass: determine number of classes from first model file
	int nr_classes = 0;
	int first_iter = -1;

	for (int it = 0; it <= 999; it++)
	{
		std::ostringstream oss;
		oss << job_dir << "run_it" << std::setw(3) << std::setfill('0') << it << "_model.star";

		if (std::ifstream(oss.str()).good())
		{
			try
			{
				MetaDataTable MD;
				MD.read(oss.str(), "model_classes");
				nr_classes = MD.numberOfObjects();
				first_iter = it;
			}
			catch (...) {}
			break;
		}
	}

	if (nr_classes == 0 || first_iter < 0) return false;

	// Create one series per class
	std::vector<PlotSeries> class_series(nr_classes);
	for (int c = 0; c < nr_classes; c++)
	{
		std::ostringstream oss;
		oss << "Class " << (c + 1);
		class_series[c].label = oss.str();
		int ci = c % n_colors;
		class_series[c].r = series_colors[ci][0];
		class_series[c].g = series_colors[ci][1];
		class_series[c].b = series_colors[ci][2];
	}

	bool found_any = false;

	for (int it = first_iter; it <= 999; it++)
	{
		std::ostringstream oss;
		oss << job_dir << "run_it" << std::setw(3) << std::setfill('0') << it << "_model.star";

		if (!std::ifstream(oss.str()).good())
		{
			if (found_any) break;
			continue;
		}

		try
		{
			MetaDataTable MD;
			MD.read(oss.str(), "model_classes");

			int c = 0;
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MD)
			{
				if (c >= nr_classes) break;
				RFLOAT class_dist;
				if (MD.getValue(EMDL_MLMODEL_PDF_CLASS, class_dist))
				{
					class_series[c].x.push_back(it);
					class_series[c].y.push_back(class_dist * 100.0); // as percentage
					found_any = true;
				}
				c++;
			}
		}
		catch (...) { continue; }
	}

	if (!found_any) return false;

	for (int c = 0; c < nr_classes; c++)
		plot->addSeries(class_series[c]);

	plot->setTitle("Class distribution");
	plot->setAxisLabels("Iteration", "Particles (%)");
	plot->setInvertY(false);

	plot->redraw();
	return true;
}
