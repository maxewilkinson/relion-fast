#include "src/slurm_array.h"
#include "src/error.h"
#include "src/strings.h"
#include "src/pipeline_control.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <fcntl.h>
#include <unistd.h>
#include <glob.h>

void SlurmArray::initialise(bool slurm_array_option, const FileName &fn_out_dir, int verb)
{
	requested = slurm_array_option;
	active = false;
	task = 0;
	count = 1;
	start = time(NULL);
	fn_out = fn_out_dir;
	if (fn_out != "" && fn_out[fn_out.length() - 1] != '/') fn_out += "/";
	if (!requested) return;

	const char *task_id = getenv("SLURM_ARRAY_TASK_ID");
	const char *task_count = getenv("SLURM_ARRAY_TASK_COUNT");
	const char *task_min = getenv("SLURM_ARRAY_TASK_MIN");
	const char *array_job = getenv("SLURM_ARRAY_JOB_ID");
	if (task_id == NULL || task_count == NULL || array_job == NULL)
	{
		if (verb > 0)
			std::cout << " --slurm_array: not running in a SLURM array job; processing everything." << std::endl;
		return;
	}
	count = textToInteger(task_count);
	task = textToInteger(task_id) - (task_min != NULL ? textToInteger(task_min) : 0);
	job_id = array_job;
	if (count < 1 || task < 0 || task >= count)
		REPORT_ERROR("--slurm_array: unexpected SLURM_ARRAY_TASK_ID " + std::string(task_id) + " for SLURM_ARRAY_TASK_COUNT " +
				task_count + " (use consecutive task ids, e.g. --array=0-" + integerToString(count - 1) + ")");
	active = (count > 1);
	if (!active) { task = 0; count = 1; }
}

void SlurmArray::block(long n, long &first, long &last) const
{
	if (!active) { first = 0; last = n - 1; return; }
	first = (n * task) / count;
	last = (n * (task + 1)) / count - 1;
}

bool SlurmArray::inBlock(long i, long n) const
{
	long first, last;
	block(n, first, last);
	return i >= first && i <= last;
}

void SlurmArray::printBlock(long n, long nr_to_do, const std::string &items) const
{
	if (!active) return;
	long first, last;
	block(n, first, last);
	std::cout << " SLURM array job " << job_id << ", task " << task + 1 << " of " << count << ": " << items << " "
	          << first + 1 << " to " << last + 1 << " of " << n << ", " << nr_to_do << " to process"
	          << (nr_to_do < last - first + 1 ? " (the others are done)" : "") << std::endl;
}

bool SlurmArray::taskFinished(long nr_done, const std::string &items, const std::string &outputs,
		const std::vector<std::string> &extra_lines, std::vector<std::string> *all_extra_lines)
{
	if (!active) return true;
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	mktree(dir);
	char host[256] = {0};
	gethostname(host, sizeof(host) - 1);
	const double seconds = difftime(time(NULL), start);
	const FileName fn_marker = dir + "task" + integerToString(task) + ".done";
	{
		FILE *fh = fopen(fn_marker.c_str(), "w");
		if (fh == NULL) REPORT_ERROR("Cannot write " + fn_marker);
		fprintf(fh, "%s %ld %s %.0f s\n", host, nr_done, items.c_str(), seconds);
		for (size_t i = 0; i < extra_lines.size(); i++)
			fprintf(fh, "%s\n", extra_lines[i].c_str());
		fflush(fh);
		fsync(fileno(fh));
		fclose(fh);
	}
	std::cout << " SLURM array task " << task + 1 << " of " << count << " has processed " << nr_done << " " << items
	          << " in " << seconds << " s on " << host << std::endl;

	int nr_finished = 0;
	for (int i = 0; i < count; i++)
		if (exists(dir + "task" + integerToString(i) + ".done")) nr_finished++;
	if (nr_finished < count)
	{
		std::cout << " " << nr_finished << " of " << count << " array tasks have finished; the last one writes "
		          << outputs << std::endl;
		pipeline_control_outputname = "";
		return false;
	}
	const int fd = open((dir + "write_output").c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
	if (fd < 0)
	{
		pipeline_control_outputname = "";
		return false; // another task that finished at the same time writes the output
	}
	close(fd);
	std::cout << " All " << count << " array tasks have finished; writing " << outputs << " ..." << std::endl;

	if (all_extra_lines != NULL) all_extra_lines->clear();
	for (int i = 0; i < count; i++)
	{
		std::ifstream fh((dir + "task" + integerToString(i) + ".done").c_str());
		std::string line;
		std::getline(fh, line); // host, number processed, time
		// (also printed here: lines that tasks on several nodes append to run.out at the same time can be lost)
		std::cout << "  task " << i + 1 << ": " << line << std::endl;
		while (std::getline(fh, line))
			if (all_extra_lines != NULL && line != "") all_extra_lines->push_back(line);
	}
	return true;
}

void SlurmArray::followerDone() const
{
	if (active) pipeline_control_outputname = "";
}

void SlurmArray::cleanup() const
{
	if (!active) return;
	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	for (int i = 0; i < count; i++)
		remove((dir + "task" + integerToString(i) + ".done").c_str());
	remove((dir + "write_output").c_str());
	rmdir(dir.c_str());
	glob_t g;
	if (glob((fn_out + ".slurm_array_*/*").c_str(), 0, NULL, &g) == 0)
		for (size_t i = 0; i < g.gl_pathc; i++)
			remove(g.gl_pathv[i]);
	globfree(&g);
	if (glob((fn_out + ".slurm_array_*").c_str(), GLOB_ONLYDIR, NULL, &g) == 0)
		for (size_t i = 0; i < g.gl_pathc; i++)
			rmdir(g.gl_pathv[i]);
	globfree(&g);
}
