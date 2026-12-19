/*
 * MP3 quantization
 *
 * Copyright (c) 1999 Mark Taylor
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Library General Public
 * License as published by the Free Software Foundation; either
 * version 2 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Library General Public License for more details.
 *
 * You should have received a copy of the GNU Library General Public
 * License along with this library; if not, write to the
 * Free Software Foundation, Inc., 59 Temple Place - Suite 330,
 * Boston, MA 02111-1307, USA.
 */
 
 /*
 LAME-X | LAME extended MP3 encoder 
 Modified by Jukka Poikolainen / Poikosoft / https://www.poikosoft.com
 Modifications Copyright(c) Jukka Poikolainen & Poikosoft
*/

#ifndef LAME_QUANTIZE_H
#define LAME_QUANTIZE_H

void    CBR_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                           const LAME_FLOAT ms_ratio[2], const III_psy_ratio ratio[2][2]);

void    VBR_new_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                               const LAME_FLOAT ms_ratio[2], const III_psy_ratio ratio[2][2]);

void    ABR_iteration_loop(lame_internal_flags * gfc, const LAME_FLOAT pe[2][2],
                           const LAME_FLOAT ms_ratio[2], const III_psy_ratio ratio[2][2]);


#endif /* LAME_QUANTIZE_H */
