/***************************************************************************
 *
 * Import of cryoSPARC particles (.cs files) as a RELION particles STAR file.
 *
 * The conventions of the orientations follow csparc2star.py of pyem (Daniel Asarnow, https://github.com/asarnow/pyem).
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 ***************************************************************************/

#ifndef CRYOSPARC_IMPORT_H
#define CRYOSPARC_IMPORT_H

#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include <src/filename.h>
#include <src/metadata_table.h>

// A .cs file: a NumPy file (.npy) with a one-dimensional structured array
class CsFile
{
public:
	struct Field
	{
		char kind;             // f, u, i, b (numbers) or S (string)
		int size;              // of one element, in bytes
		int count;             // number of elements per particle
		std::vector<int> shape;
		size_t offset;         // in a row
	};

	std::string fn;
	std::map<std::string, Field> fields;
	size_t nr_rows, row_size;

	CsFile(): nr_rows(0), row_size(0), header_size(0) {}

	void readHeader(const std::string &fn_in);
	void readData();

	bool has(const std::string &name) const { return fields.count(name) > 0; }
	const Field *find(const std::string &name) const;

	double getDouble(const Field *field, size_t row, int element = 0) const;
	unsigned long long getUnsigned(const Field *field, size_t row, int element = 0) const;
	std::string getString(const Field *field, size_t row) const;

private:
	size_t header_size;
	std::vector<char> data;
};

class CryosparcImporter
{
public:
	enum FlipMode { FLIP_AUTO, FLIP_YES, FLIP_NO };

	// Input
	FileName fn_cs;            // .cs file with particles
	FileName fn_passthrough;   // Passthrough .cs file(s) (may be a wildcard or a list), or empty to find them
	FileName fn_mics;          // Micrographs STAR file to which the particles will be assigned (optional)
	FileName fn_project;       // cryoSPARC project directory (empty: find it from the location of the .cs file)
	FileName fn_odir, fn_out;  // Output directory and STAR file
	FileName optics_group_name;
	FlipMode flip_mode;        // Flip the Y axis of the coordinates?
	bool do_measure_shifts;    // Measure the shift of every micrograph of fn_mics relative to cryoSPARC's?
	bool do_reextract;         // Make orientations, offsets and CTF parameters describe particles that are re-extracted from fn_mics?

	CryosparcImporter(): flip_mode(FLIP_AUTO), do_measure_shifts(true), do_reextract(false) {}

	void run();

private:
	// A field of the particles, and the file it is in
	struct Column
	{
		const CsFile *file;
		const CsFile::Field *field;
		const std::vector<size_t> *rows; // row of every particle in this file, NULL if they are the same
		Column(): file(NULL), field(NULL), rows(NULL) {}
		operator bool() const { return file != NULL; }
		size_t row(size_t ipart) const { return (rows == NULL) ? ipart : (*rows)[ipart]; }
		double operator()(size_t ipart, int element = 0) const { return file->getDouble(field, row(ipart), element); }
		unsigned long long id(size_t ipart) const { return file->getUnsigned(field, row(ipart)); }
		std::string str(size_t ipart) const { return file->getString(field, row(ipart)); }
	};

	// One micrograph of the particles
	struct Micrograph
	{
		std::string cs_path;   // as in the .cs file
		FileName name;         // for rlnMicrographName
		long int imic;         // in the micrographs STAR file, -1 if it is not there
		int group;             // optics group in the micrographs STAR file (from 0)
		long int xdim, ydim;   // size in pixels of the micrograph to which the coordinates refer
	};

	std::vector<CsFile> files;                       // files[0] has the particles, the others are passthrough files
	std::vector<std::vector<size_t> > file_rows;
	size_t nr_parts;

	std::vector<Micrograph> mics;
	std::vector<int> part_mic;                       // micrograph of every particle

	Column find(const std::string &name) const;      // in the first file that has it
	Column findIn(size_t ifile, const std::string &name) const;
	bool joinByUid(CsFile &file, std::vector<size_t> &rows, size_t &nr_missing) const;
	void readInput();
	void findProjectDirectory();
	void linkDirectory(const std::string &path, std::map<std::string, bool> &links);
	std::string getImagePath(const std::string &cs_path, std::map<std::string, bool> &links);
	void readMicrographNames(std::map<std::string, bool> &links);
	void matchMicrographs(const MetaDataTable &MDmics);
	bool checkOrientation(const std::vector<std::string> &stack_names, bool &is_flipped, double &cc_best, double &cc_other, double &cc_signed);
	void measureShifts(const std::vector<std::string> &stack_names, bool is_flipped, std::vector<double> &shift_x, std::vector<double> &shift_y, std::vector<double> &shift_cc);
};

#endif
