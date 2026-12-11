// Distributed under the Boost Software License, Version 1.0.
#pragma once
#include "octotiger/unitiger/pan_fv_checkpoint.hpp"
#include "octotiger/unitiger/pan_dg_numerics.hpp"
#include <silo.h>
#include <string>
#include <stdexcept>

namespace octotiger::pan_dg {
inline void write_fv_state(DBfile* db,const pan_fv_checkpoint& state) {
    const int count=static_cast<int>(state.selected.size());
    if (!count) return;
    const int dims[]={subcells_per_cell,state.field_count,count};
    if (DBWrite(db,"pan_fv_cells",state.selected.data(),&count,1,DB_INT)<0 ||
        DBWrite(db,"pan_fv_gas",state.values.get(),dims,3,DB_DOUBLE)<0)
        throw std::runtime_error("Failed to write Pan FV subcells");
}

inline void read_fv_state(DBfile* db,const std::string& leaf,int cells,pan_fv_checkpoint& state) {
    const auto ids=leaf+"/pan_fv_cells",gas=leaf+"/pan_fv_gas";
    const bool has_ids=DBInqVarExists(db,ids.c_str()),has_gas=DBInqVarExists(db,gas.c_str());
    if (!has_ids && !has_gas) { state.resize(0); return; }
    int count=0,dims[3];
    if (!has_ids || !has_gas || DBGetVarType(db,ids.c_str())!=DB_INT ||
        DBGetVarDims(db,ids.c_str(),1,&count)!=1 || count<=0 || count>cells ||
        DBGetVarType(db,gas.c_str())!=DB_DOUBLE || DBGetVarDims(db,gas.c_str(),3,dims)!=3 ||
        dims[0]!=subcells_per_cell || (dims[1]!=fields && dims[1]!=fields+1) || dims[2]!=count)
        throw std::runtime_error("Invalid Pan FV dimensions in leaf "+leaf);
    pan_fv_checkpoint next;
    next.resize(count,dims[1]);
    if (DBReadVar(db,ids.c_str(),next.selected.data())!=0)
        throw std::runtime_error("Failed to read Pan FV cell indices in leaf "+leaf);
    int previous=-1;
    for (int c:next.selected) {
        if (c<=previous || c>=cells) throw std::runtime_error("Invalid Pan FV cell index in leaf "+leaf);
        previous=c;
    }
    if (DBReadVar(db,gas.c_str(),next.values.get())!=0)
        throw std::runtime_error("Failed to read Pan FV gas state in leaf "+leaf);
    state=std::move(next);
}
}
