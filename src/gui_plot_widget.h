/***************************************************************************
 *
 * Simple line-chart plot widget for RELION GUI
 * Shows resolution convergence (auto-refine) or class distributions
 * (2D/3D classification) by parsing per-iteration _model.star files.
 *
 ***************************************************************************/

#ifndef GUI_PLOT_WIDGET_H
#define GUI_PLOT_WIDGET_H

#include <FL/Fl.H>
#include <FL/Fl_Widget.H>
#include <FL/Fl_Window.H>
#include <FL/Fl_Button.H>
#include <string>
#include <vector>

struct PlotSeries
{
	std::string label;
	std::vector<double> x;
	std::vector<double> y;
	unsigned char r, g, b;
};

class PlotWidget : public Fl_Widget
{
public:
	PlotWidget(int X, int Y, int W, int H, const char* title = 0);

	void clear();
	void addSeries(const PlotSeries& s);
	void setAxisLabels(const std::string& x_label, const std::string& y_label);
	void setTitle(const std::string& title);
	// If true, Y axis is inverted (lower values = better, e.g. resolution in Angstrom)
	void setInvertY(bool invert) { invert_y = invert; }

protected:
	void draw() override;

private:
	std::vector<PlotSeries> series;
	std::string x_label, y_label, plot_title;
	bool invert_y;

	// Layout constants
	static const int margin_left = 70;
	static const int margin_right = 20;
	static const int margin_top = 40;
	static const int margin_bottom = 40;
	static const int legend_line_len = 20;

	void drawAxes(double xmin, double xmax, double ymin, double ymax);
	void drawGrid(double xmin, double xmax, double ymin, double ymax);
	void drawSeries(const PlotSeries& s, double xmin, double xmax, double ymin, double ymax);
	void drawLegend();

	int dataToScreenX(double val, double vmin, double vmax);
	int dataToScreenY(double val, double vmin, double vmax);
};

// Window that shows a plot for a given job directory
class PlotWindow : public Fl_Window
{
public:
	PlotWindow(int w, int h, const char* title);

	// Load data from a RELION job output directory
	// Returns false if no plottable data found
	bool loadJobData(const std::string& job_dir);

private:
	PlotWidget* plot;

	bool loadAutoRefineData(const std::string& job_dir);
	bool loadClassificationData(const std::string& job_dir);
};

#endif // GUI_PLOT_WIDGET_H
