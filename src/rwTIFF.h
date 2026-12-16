/***************************************************************************
 *
 * Author: "Takanori Nakane"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#ifndef RWTIFF_H
#define RWTIFF_H

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

// I/O prototypes
/** TIFF Reader
  * @ingroup TIFF
*/
int readTIFF(TIFF* ftiff, long int img_select, bool readdata=false, bool isStack=false, const FileName &name="")
{
//#define DEBUG_TIFF
#ifdef DEBUG_TIFF
	printf("DEBUG readTIFF: Reading TIFF file. img_select %d\n", img_select);
#endif

	long int _xDim,_yDim,_zDim;
	long int _nDim;

	// These are libtiff's types.
	uint32_t width, length; // apparent dimensions in the file
	uint16_t sampleFormat, bitsPerSample, resolutionUnit;
	float xResolution;
	
	if (TIFFGetField(ftiff, TIFFTAG_IMAGEWIDTH, &width) != 1 ||
	    TIFFGetField(ftiff, TIFFTAG_IMAGELENGTH, &length) != 1)
	{
		REPORT_ERROR("The input TIFF file does not have the width or height field.");
	}

	// true image dimensions
	_xDim = width;
	_yDim = length;
	_zDim = 1;
	_nDim = 1;
	TIFFGetFieldDefaulted(ftiff, TIFFTAG_BITSPERSAMPLE, &bitsPerSample);
	TIFFGetFieldDefaulted(ftiff, TIFFTAG_SAMPLEFORMAT, &sampleFormat);

	// Find the number of frames
	while (TIFFSetDirectory(ftiff, _nDim) != 0) _nDim++;
	// and go back to the start
	TIFFSetDirectory(ftiff, 0);

#ifdef DEBUG_TIFF
	printf("TIFF width %d, length %d, nDim %d, sample format %d, bits per sample %d\n", 
	       width, length, _nDim, sampleFormat, bitsPerSample);
#endif

	// Detect 4-bit packed TIFFs. This is IMOD's own extension.
	// It is not easy to detect this format. Here we check only the image size.
	// See IMOD's iiTIFFCheck() in libiimod/iitif.c and sizeCanBe4BitK2SuperRes() in libiimod/mrcfiles.c.
	bool packed_4bit = false;
	if (bitsPerSample == 8 && ((width == 5760 && length == 8184)  || (width == 8184  && length == 5760) || // K3 SR: 11520 x 8184
	                           (width == 4092 && length == 11520) || (width == 11520 && length == 4092) ||
	                           (width == 3710 && length == 7676)  || (width == 7676  && length == 3710) || // K2 SR: 7676 x 7420
	                           (width == 3838 && length == 7420)  || (width == 7420  && length == 3838)))
	{
		packed_4bit = true;
        	_xDim *= 2;
	}

	DataType datatype;

	if (packed_4bit)
	{
		datatype = UHalf;
	}
	else if (bitsPerSample == 8 && sampleFormat == SAMPLEFORMAT_UINT)
	{
		datatype = UChar;
	}
	else if (bitsPerSample == 8 && sampleFormat == SAMPLEFORMAT_INT)
	{
		datatype = SChar;
	}
	else if (bitsPerSample == 16 && sampleFormat == SAMPLEFORMAT_UINT)
	{
		datatype = UShort;
	}
	else if (bitsPerSample == 16 && sampleFormat == SAMPLEFORMAT_INT)
	{
		datatype = SShort;
	}
	else if (bitsPerSample == 32 && sampleFormat == SAMPLEFORMAT_IEEEFP)
	{
		datatype = Float;
	}
	else
	{
		std::cerr << "Unsupported TIFF format in " << name << ": sample format = " << sampleFormat << ", bits per sample = " << bitsPerSample << std::endl;
		REPORT_ERROR("Unsupported TIFF format.\n");
	}
	
	MDMainHeader.setValue(EMDL_IMAGE_DATATYPE, (int)datatype);

	if (TIFFGetField(ftiff, TIFFTAG_RESOLUTIONUNIT, &resolutionUnit) == 1 &&
	    TIFFGetField(ftiff, TIFFTAG_XRESOLUTION, &xResolution) == 1)
	{
		// We don't support anistropic pixel size
		if (resolutionUnit == RESUNIT_INCH)
		{
			MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_X, RFLOAT(2.54E8 / xResolution)); // 1 inch = 2.54 cm
			MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Y, RFLOAT(2.54E8 / xResolution));
		}
		else if (resolutionUnit == RESUNIT_CENTIMETER)
		{
			MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_X, RFLOAT(1.00E8 / xResolution));
			MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Y, RFLOAT(1.00E8 / xResolution));
		}
#ifdef DEBUG_TIFF
		std::cout << "resolutionUnit = " << resolutionUnit << " xResolution = " << xResolution << std::endl;
		RFLOAT angpix;
		MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, angpix);
		std::cout << "pixel size = " << angpix << std::endl;
#endif
	}

	// TODO: TIFF is always a stack, isn't it?
	if (isStack)
	{
		_zDim = 1;
		replaceNsize=_nDim;
		std::stringstream Num;
		std::stringstream Num2;
		if (img_select >= (int)_nDim)
		{
			Num  << (img_select + 1);
			Num2 << _nDim;
			REPORT_ERROR((std::string)"readTIFF: Image number " + Num.str() + " exceeds stack size " + Num2.str() + " of image " + name);
		}
	}
	else
		replaceNsize=0;

	// Map the parameters
	if (isStack && img_select==-1)
		_zDim = 1;
	else if(isStack && img_select!=-1)
		_zDim = _nDim = 1;

	data.setDimensions(_xDim, _yDim, _zDim, _nDim);
	data.coreAllocateReuse();
	
	/*
	if ( header->mx && header->a!=0)//ux
		MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_X,(RFLOAT)header->a/header->mx);
	if ( header->my && header->b!=0)//yx
		MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Y,(RFLOAT)header->b/header->my);
	if ( header->mz && header->c!=0)//zx
		MDMainHeader.setValue(EMDL_IMAGE_SAMPLINGRATE_Z,(RFLOAT)header->c/header->mz);
	*/

	if (readdata)
	{
		if (img_select == -1) img_select = 0; // img_select starts from 0

		size_t haveread_n = 0;
		// Unpacked data is converted row by row straight into its place in the Y-flipped image (see below), which
		// saves a pass over the image; 4-bit packed data is converted contiguously and flipped afterwards
		const bool flip_while_reading = !packed_4bit;
		for (int i = 0; i < _nDim; i++)
		{
			TIFFSetDirectory(ftiff, img_select);
			const size_t frame_start = haveread_n;

			// Make sure image property is consistent for all frames
			uint32_t cur_width, cur_length;
			uint16_t cur_sampleFormat, cur_bitsPerSample;

			if (TIFFGetField(ftiff, TIFFTAG_IMAGEWIDTH, &cur_width) != 1 ||
			    TIFFGetField(ftiff, TIFFTAG_IMAGELENGTH, &cur_length) != 1)
			{
				REPORT_ERROR(name + ": The input TIFF file does not have the width or height field.");
			}
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_BITSPERSAMPLE, &cur_bitsPerSample);
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_SAMPLEFORMAT, &cur_sampleFormat);
			if ((cur_width != width) || (cur_length != length) || (cur_bitsPerSample != bitsPerSample) ||
			    (cur_sampleFormat != sampleFormat))
			{
				REPORT_ERROR(name + ": All frames in a TIFF should have same width, height and pixel format.\n");
			}

			tsize_t stripSize = TIFFStripSize(ftiff);
			tstrip_t numberOfStrips = TIFFNumberOfStrips(ftiff);
			// (16 bytes more for the fast LZW decoder)
			tdata_t buf = _TIFFmalloc(stripSize + 16);
#ifdef DEBUG_TIFF
			size_t readsize_n = stripSize * 8 / bitsPerSample;
			std::cout << "TIFF stripSize=" << stripSize << " numberOfStrips=" << numberOfStrips << " readsize_n=" << readsize_n << std::endl;
#endif
			// LZW strips without predictor are decoded from their raw bytes by tiffLzwDecodeFast (identical bytes,
			// about 7 times faster than libtiff 4.0); anything else, and any strip it declines, by libtiff.
			// RELION_FAST_TIFF=0: always libtiff.
			static const bool fast_tiff_on = (getenv("RELION_FAST_TIFF") == NULL || atoi(getenv("RELION_FAST_TIFF")) != 0);
			uint16_t compression = COMPRESSION_NONE, predictor = PREDICTOR_NONE, fillOrder = FILLORDER_MSB2LSB, planar = PLANARCONFIG_CONTIG, spp = 1;
			uint32_t rowsPerStrip = length;
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_COMPRESSION, &compression);
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_FILLORDER, &fillOrder);
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_PLANARCONFIG, &planar);
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_SAMPLESPERPIXEL, &spp);
			TIFFGetFieldDefaulted(ftiff, TIFFTAG_ROWSPERSTRIP, &rowsPerStrip);
			if (compression == COMPRESSION_LZW) TIFFGetFieldDefaulted(ftiff, TIFFTAG_PREDICTOR, &predictor);
			// (libtiff swaps the bytes of 16- and 32-bit samples of files in the other byte order after decoding)
			const bool fast_lzw = fast_tiff_on && compression == COMPRESSION_LZW && predictor == PREDICTOR_NONE &&
			                      fillOrder == FILLORDER_MSB2LSB && planar == PLANARCONFIG_CONTIG && spp == 1 &&
			                      !TIFFIsTiled(ftiff) && rowsPerStrip > 0 && (bitsPerSample == 8 || !TIFFIsByteSwapped(ftiff));
			std::vector<unsigned char> rawStrip;
			for (tstrip_t strip = 0; strip < numberOfStrips; strip++)
			{
				tsize_t actually_read = -1;
				if (fast_lzw)
				{
					const uint32_t row0 = (uint32_t)strip * rowsPerStrip;
					const tsize_t expected = (row0 < length) ? TIFFVStripSize(ftiff, std::min(rowsPerStrip, length - row0)) : 0;
					uint64_t *byteCounts = NULL;
					if (expected > 0 && expected <= stripSize && TIFFGetField(ftiff, TIFFTAG_STRIPBYTECOUNTS, &byteCounts) == 1 &&
					    byteCounts != NULL && byteCounts[strip] > 0)
					{
						const size_t nraw = byteCounts[strip];
						if (rawStrip.size() < nraw + 8) rawStrip.resize(nraw + 8);
						if (TIFFReadRawStrip(ftiff, strip, rawStrip.data(), nraw) == (tsize_t)nraw &&
						    tiffLzwDecodeFast(rawStrip.data(), nraw, (unsigned char*)buf, expected) == (long)expected)
							actually_read = expected;
					}
				}
				if (actually_read == -1)
					actually_read = TIFFReadEncodedStrip(ftiff, strip, buf, stripSize);
				if (actually_read == -1)
					REPORT_ERROR((std::string)"Failed to read an image data from " + name);
				tsize_t actually_read_n = actually_read * 8 / bitsPerSample;
#ifdef DEBUG_TIFF
				std::cout << "Reading strip: " << strip << "actually read byte:" << actually_read << std::endl;
#endif
				if (packed_4bit)
					actually_read_n *= 2; // convert physical size to logical size
				if (flip_while_reading)
				{
					const size_t bytes_per_element = bitsPerSample / 8;
					char *src = (char*)buf;
					size_t e = haveread_n - frame_start, left = actually_read_n;
					while (left > 0)
					{
						const size_t y = e / _xDim, x = e % _xDim;
						if (y >= (size_t)_yDim)
							REPORT_ERROR((std::string)"More image data than the image size in " + name);
						const size_t m = std::min(left, (size_t)_xDim - x);
						castPage2T(src, MULTIDIM_ARRAY(data) + frame_start + (_yDim - 1 - y) * _xDim + x, datatype, m);
						src += m * bytes_per_element;
						e += m;
						left -= m;
					}
				}
				else
					castPage2T((char*)buf, MULTIDIM_ARRAY(data) + haveread_n, datatype, actually_read_n);
				haveread_n += actually_read_n;
			}

			_TIFFfree(buf);
			img_select++;
		}

		/* Flip the Y axis.
 
		   In an MRC file, the origin is bottom-left, +X to the right, +Y to the top.
		   (c.f. Fig. 2 of Heymann et al, JSB 2005 https://doi.org/10.1016/j.jsb.2005.06.001
		   IMOD's interpretation http://bio3d.colorado.edu/imod/doc/mrc_format.txt)
		   3dmod (from IMOD) and e2display.py (from EMAN2) display like this.

		   relion_display has the origin at top-left, +X to the right, +Y to the bottom.
		   GIMP and ImageJ display in this way as well.
		   A TIFF file, with TIFFTAG_ORIENTATION = 1 (default), shares this convention.

		   So, the origin and the direction of the Y axis are the opposite between MRC and TIFF.
		   IMOD, EMAN2, SerialEM and MotionCor2 flip the Y axis whenever they read or write a TIFF file.
		   We follow this.
		*/

		const int ylim = _yDim / 2, z = 0;
		for (int n = 0; n < _nDim && !flip_while_reading; n++)
		{
			for (int y1 = 0; y1 < ylim; y1++)
			{
				const int y2 = _yDim - 1 - y1;
				T *row1 = &DIRECT_NZYX_ELEM(data, n, z, y1, 0);
				std::swap_ranges(row1, row1 + _xDim, &DIRECT_NZYX_ELEM(data, n, z, y2, 0));
			}
		}
	}

	return 0;
}

#endif
