#include "src/slurm_array.h"
#include "src/error.h"
#include "src/strings.h"
#include "src/pipeline_control.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <cerrno>
#include <cstring>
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

// Contiguous part [first, last] of n items for this task
static void taskBlock(long n, int task, int count, long &first, long &last)
{
	first = (n * task) / count;
	last = (n * (task + 1)) / count - 1;
}

// The stored list: a line "<n> <number of items>", the item indices (one per line) and a line "end"
static bool readTodoList(const FileName &fn, long n, std::vector<long> &list)
{
	list.clear();
	std::ifstream fh(fn.c_str());
	if (!fh) return false;
	long n_file, nr;
	if (!(fh >> n_file >> nr) || n_file != n || nr < 0 || nr > n) return false;
	list.resize(nr);
	for (long i = 0; i < nr; i++)
		if (!(fh >> list[i]) || list[i] < 0 || list[i] >= n) { list.clear(); return false; }
	std::string end;
	if (!(fh >> end) || end != "end") { list.clear(); return false; }
	return true;
}

std::vector<long> SlurmArray::part(const std::vector<long> &todo, long n)
{
	n_all = n;
	n_todo = n_mine = todo.size();
	if (!active) return todo;

	const FileName dir = fn_out + ".slurm_array_" + job_id + "/";
	mktree(dir);
	const FileName fn_list = dir + "todo";
	std::vector<long> list;
	bool have_list = readTodoList(fn_list, n, list);
	if (!have_list)
	{
		// Write this process's list to a file of its own and link it to fn_list: the link fails if another process
		// was first, and a linked list is always complete
		char host[256] = {0};
		gethostname(host, sizeof(host) - 1);
		const FileName fn_tmp = fn_list + "." + host + "." + integerToString(getpid());
		FILE *fh = fopen(fn_tmp.c_str(), "w");
		if (fh != NULL)
		{
			fprintf(fh, "%ld %ld\n", n, (long)todo.size());
			for (size_t i = 0; i < todo.size(); i++)
				fprintf(fh, "%ld\n", todo[i]);
			fprintf(fh, "end\n");
			fflush(fh);
			fsync(fileno(fh));
			const bool written = !ferror(fh);
			fclose(fh);
			if (written && link(fn_tmp.c_str(), fn_list.c_str()) != 0 && errno != EEXIST)
				std::cerr << " WARNING: --slurm_array cannot link " << fn_tmp << " to " << fn_list << ": " << strerror(errno) << std::endl;
			remove(fn_tmp.c_str());
		}
		have_list = readTodoList(fn_list, n, list);
	}

	std::vector<bool> is_todo(n, false);
	for (size_t i = 0; i < todo.size(); i++)
		if (todo[i] >= 0 && todo[i] < n) is_todo[todo[i]] = true;
	std::vector<long> mine;
	long first, last;
	if (have_list)
	{
		n_todo = list.size();
		taskBlock(n_todo, task, count, first, last);
		for (long j = first; j <= last; j++)
			if (is_todo[list[j]]) mine.push_back(list[j]); // (not if done since the list was stored)
	}
	else
	{
		// No shared list (e.g. a file system without hard links): a contiguous part of the whole input
		std::cerr << " WARNING: --slurm_array cannot share the list of unfinished items in " << dir
		          << "; each task takes a fixed part of the whole input list instead." << std::endl;
		taskBlock(n, task, count, first, last);
		for (size_t i = 0; i < todo.size(); i++)
			if (todo[i] >= first && todo[i] <= last) mine.push_back(todo[i]);
	}
	n_mine = mine.size();
	return mine;
}

void SlurmArray::printPart(const std::string &items) const
{
	if (!active) return;
	std::cout << " SLURM array job " << job_id << ", task " << task + 1 << " of " << count << ": " << n_mine << " of the "
	          << n_todo << " " << items;
	if (n_todo < n_all) std::cout << " still to be done (" << n_all << " in total)";
	std::cout << std::endl;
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
