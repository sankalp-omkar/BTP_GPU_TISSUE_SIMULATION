/*****************************************************************************
 *                 - Copyright (C) - 2020 - InfinyTech3D -                   *
 *                                                                           *
 * This file is part of the Tearing plugin for the SOFA framework.           *
 *                                                                           *
 * Commercial License Usage:                                                 *
 * Licensees holding valid commercial license from InfinyTech3D may use this *
 * file in accordance with the commercial license agreement provided with    *
 * the Software or, alternatively, in accordance with the terms contained in *
 * a written agreement between you and InfinyTech3D. For further information *
 * on the licensing terms and conditions, contact: contact@infinytech3d.com  *
 *                                                                           *
 * GNU General Public License Usage:                                         *
 * Alternatively, this file may be used under the terms of the GNU General   *
 * Public License version 3. The licenses are as published by the Free       *
 * Software Foundation and appearing in the file LICENSE.GPL3 included in    *
 * the packaging of this file. Please review the following information to    *
 * ensure the GNU General Public License requirements will be met:           *
 * https://www.gnu.org/licenses/gpl-3.0.html.                                *
 *                                                                           *
 * Authors: see Authors.txt                                                  *
 * Further information: https://infinytech3d.com                             *
 ****************************************************************************/
#pragma once
#include <Tearing/BaseTearingEngine.h>
#include <Tearing/StageProfiler.h>   // [STAGE-PROFILER] timing only - no behavior change

#include <sofa/simulation/AnimateBeginEvent.h>
#include <sofa/simulation/AnimateEndEvent.h>
#include <sofa/core/objectmodel/KeypressedEvent.h>

#include <sofa/component/mechanicalload/ConstantForceField.h>
#include <sofa/component/constraint/projective/FixedProjectiveConstraint.h>


namespace sofa::component::engine
{

using sofa::type::Vec3;

template <class DataTypes>
BaseTearingEngine<DataTypes>::BaseTearingEngine()
    : d_input_positions(initData(&d_input_positions, "input_position", "Input position"))
    , d_computeVertexStressMethod(initData(&d_computeVertexStressMethod, "computeVertexStressMethod", "Method used to compute the starting fracture point, among: \"WeightedAverageInverseDistance\", \"UnweightedAverage\" or \"WeightedAverageArea\""))

    , d_ignoreTriangles(initData(&d_ignoreTriangles, true, "ignoreTriangles", "option to ignore some triangles from the tearing algo"))
    , d_trianglesToIgnore(initData(&d_trianglesToIgnore, "trianglesToIgnore", "triangles that can't be choosen as starting fracture point"))

    , d_stressThreshold(initData(&d_stressThreshold, Real(55.0), "stressThreshold", "threshold value for stress"))  // [24.12 shim] Real(55.0): v24.12's initData needs the exact arithmetic type
    , d_fractureMaxLength(initData(&d_fractureMaxLength, Real(0.0), "fractureMaxLength", "fracture max length by occurence"))  // [24.12 shim] Real(0.0)
    , d_stepModulo(initData(&d_stepModulo, 20, "step", "step size"))
    , d_nbFractureMax(initData(&d_nbFractureMax, 15, "nbFractureMax", "number of fracture max done by the algorithm"))

    , d_showTearableCandidates(initData(&d_showTearableCandidates, false, "showTearableCandidates", "Flag activating rendering of fracturable triangle"))
    , d_showFracturePath(initData(&d_showFracturePath, false, "showFracturePath", "Flag activating rendering of fracture path"))
    
    , d_triangleIdsOverThreshold(initData(&d_triangleIdsOverThreshold, "triangleIdsOverThreshold", "triangles with maxStress over threshold value"))
    , d_maxStress(initData(&d_maxStress, Real(0.0), "maxStress", "maxStress"))
    , l_topology(initLink("topology", "link to the topology container"))
{
    sofa::helper::OptionsGroup m_newoptiongroup{ "WeightedAverageInverseDistance","UnweightedAverage", "WeightedAverageArea" };
    m_newoptiongroup.setSelectedItem("WeightedAverageInverseDistance");
    d_computeVertexStressMethod.setValue(m_newoptiongroup);

    addInput(&d_input_positions);
    addInput(&d_stressThreshold);
    addInput(&d_fractureMaxLength);

    addInput(&d_ignoreTriangles);
    addAlias(&d_ignoreTriangles, "ignoreTriangleAtStart");

    addOutput(&d_triangleIdsOverThreshold);
    addOutput(&d_maxStress);
}

template <class DataTypes>
void BaseTearingEngine<DataTypes>::init()
{
    this->f_listening.setValue(true);

    // Get topology container
    if (l_topology.empty())
    {
        msg_info() << "link to Topology container should be set to ensure right behavior. First Topology found in current context will be used.";
        l_topology.set(this->getContext()->getMeshTopologyLink());
    }

    m_topology = l_topology.get();
    msg_info() << "Topology path used: '" << l_topology.getLinkedPath() << "'";

    if (m_topology == nullptr)
    {
        msg_error() << "No topology component found at path: " << l_topology.getLinkedPath() << ", nor in current context: " << this->getContext()->name;
        sofa::core::objectmodel::BaseObject::d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    // Get Topology Modifier
    TriangleSetTopologyModifier* _modifier = nullptr;
    m_topology->getContext()->get(_modifier);
    if (!_modifier)
    {
        msg_error() << "Missing component: Unable to get TriangleSetTopologyModifier from the current context.";
        sofa::core::objectmodel::BaseObject::d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }

    // Get Geometry Algorithm
    TriangleSetGeometryAlgorithms<DataTypes>* _triangleGeo = nullptr;
    m_topology->getContext()->get(_triangleGeo);
    if (!_triangleGeo)
    {
        msg_error() << "Missing component: Unable to get TriangleSetGeometryAlgorithms from the current context.";
        sofa::core::objectmodel::BaseObject::d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
        return;
    }


    m_topology->getContext()->get(m_triangularFEM);
    if (m_triangularFEM)
    {
        msg_info() << "Using TriangularFEMForceField component";
       
        helper::ReadAccessor< Data<VecTriangleFEMInformation> > triangleFEMInf(m_triangularFEM->d_triangleInfo);
        
    }
    else
    {
        m_topology->getContext()->get(m_triangularFEMOptim);
        if (m_triangularFEMOptim)
        {
            msg_info() << "Using TriangularFEMForceFieldOptim component";
        }
        else
        {
            msg_error() << "Missing component: Unable to get TriangularFEMForceField or TriangularFEMForceFieldOptim from the current context.";
            sofa::core::objectmodel::BaseObject::d_componentState.setValue(sofa::core::objectmodel::ComponentState::Invalid);
            return;
        }
    }
    

    if (d_ignoreTriangles.getValue())
        computeTriangleToSkip();

    
    if (m_tearingAlgo == nullptr)
        m_tearingAlgo = std::make_unique<TearingAlgorithms<DataTypes> >(m_topology, _modifier, _triangleGeo);

    sofa::core::objectmodel::BaseObject::d_componentState.setValue(sofa::core::objectmodel::ComponentState::Valid);

}

template <class DataTypes>
void BaseTearingEngine<DataTypes>::reinit()
{
	update();
}

template <class DataTypes>
void BaseTearingEngine<DataTypes>::doUpdate()
{
    if (sofa::core::objectmodel::BaseObject::d_componentState.getValue() != sofa::core::objectmodel::ComponentState::Valid)
        return;

    
   
    if (d_ignoreTriangles.getValue())
    {
        if (m_tearingAlgo != nullptr) 
        {
           
            const vector<vector<int>>& TjunctionTriangle = m_tearingAlgo->getTjunctionTriangles();
            helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);
           
            
            triangleToSkip.clear();

            computeTriangleToSkip();
           
            if (TjunctionTriangle.size())
                processTjunctionTriangle(TjunctionTriangle, triangleToSkip);

        }
       
    }
    else
    {
        vector<Index> emptyIndexList;
        d_trianglesToIgnore.setValue(emptyIndexList);
    }


    // [STAGE-PROFILER] their stage 1: per-triangle stress update
    {
        const std::chrono::steady_clock::time_point _sp0 = std::chrono::steady_clock::now();
        updateTriangleInformation();
        tearing_cpu_stageprofiler::stage(0).add(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp0).count());
    }
    // [STAGE-PROFILER] their stage 2: threshold filter
    {
        const std::chrono::steady_clock::time_point _sp0 = std::chrono::steady_clock::now();
        triangleOverThresholdPrincipalStress();
        tearing_cpu_stageprofiler::stage(1).add(
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _sp0).count());
    }
}



// --------------------------------------------------------------------------------------
// --- Computation methods
// --------------------------------------------------------------------------------------


template <class DataTypes>
void BaseTearingEngine<DataTypes>::triangleOverThresholdPrincipalStress()
{
    const VecTriangles& triangleList = m_topology->getTriangles();

    if (m_triangleInfoTearing.size() != triangleList.size()) // not ready
    {
        return;
    }

    Real threshold = d_stressThreshold.getValue();
    helper::WriteAccessor< Data<vector<Index>> > candidate(d_triangleIdsOverThreshold);
    Real& maxStress = *(d_maxStress.beginEdit());
    candidate.clear();
    maxStress = 0;
    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);
    m_maxStressTriangleIndex = InvalidID;
    for (unsigned int i = 0; i < triangleList.size(); i++)
    {
        if (std::find(triangleToSkip.begin(), triangleToSkip.end(), i) == triangleToSkip.end())
        {

            TriangleTearingInformation& tinfo = m_triangleInfoTearing[i];

            if (tinfo.maxStress >= threshold)
            {
                candidate.push_back(i);

                if (tinfo.maxStress > maxStress)
                {
                    m_maxStressTriangleIndex = i;
                    maxStress = tinfo.maxStress;
                }
            }
        }
    }
    d_maxStress.endEdit();

    if (getenv("SOFA_TEARING_SEED_PROBE") != nullptr)
    {
        int b0 = -1, b1 = -1, b2 = -1;
        Real v0 = Real(-1e300), v1 = Real(-1e300), v2 = Real(-1e300);
        int nNaN = 0, nZero = 0;
        for (unsigned int t = 0; t < m_triangleInfoTearing.size(); ++t)
        {
            const Real v = m_triangleInfoTearing[t].maxStress;
            if (!(v == v)) { ++nNaN; continue; }
            if (v == 0) ++nZero;
            if (v > v0)      { v2=v1; b2=b1; v1=v0; b1=b0; v0=v; b0=(int)t; }
            else if (v > v1) { v2=v1; b2=b1; v1=v;  b1=(int)t; }
            else if (v > v2) { v2=v;  b2=(int)t; }
        }
        printf("[seed-probe] off-top n=%d NaN=%d zero=%d t0=(%d,%.9g) t1=(%d,%.9g) t2=(%d,%.9g) stepCounter=%d\n",
               (int)m_triangleInfoTearing.size(), nNaN, nZero, b0, (double)v0, b1, (double)v1, b2, (double)v2,
               (int)this->m_stepCounter);
        fflush(stdout);
    }


    //choosing a vertex for starting fracture depending on the method    
    if(m_maxStressTriangleIndex != InvalidID)
    {
        const Triangle& selectedTri = m_topology->getTriangle(m_maxStressTriangleIndex);

        switch (d_computeVertexStressMethod.getValue().getSelectedId())
        {
        case 0: //(reciprocal-distance) weighted average
        {
            m_maxStressVertexIndex = computeVertexByInverseDistance_WeightedAverage(selectedTri);
            break;
        }
        case 1: //unweighted average
        {
            m_maxStressVertexIndex = computeVertexByUnweightedAverage(selectedTri);
            break;
        }
        case 2: //(area) weighted average
        {
            m_maxStressVertexIndex = computeVertexByArea_WeightedAverage(selectedTri);
            break;
        }
        default:
        {
            m_maxStressTriangleIndex = InvalidID; // Invalidate triangle with max stress to avoid wrond fracture
            msg_error() << "Wrong \"computeVertexStressMethod\" given";
        }
        }
    }
    // [SEED-PROBE] diagnostic-only (env-gated by SOFA_TEARING_SEED_PROBE): the
    // detection result BEFORE the caller can reset it after a fracture. Reads
    // only, changes nothing.
    if (getenv("SOFA_TEARING_SEED_PROBE") != nullptr)
    {
        printf("[seed-probe] off-detect tri=%d vert=%d thr=%.6g scanMax=%.9g selId=%d t75=%.9g t258=%.9g t443=%.9g\n",
               (int)m_maxStressTriangleIndex, (int)m_maxStressVertexIndex,
               (double)Real(d_stressThreshold.getValue()),
               (double)Real(d_maxStress.getValue()),
               (int)d_computeVertexStressMethod.getValue().getSelectedId(),
               (int)this->m_triangleInfoTearing.size() > 75 ? (double)Real(this->m_triangleInfoTearing[75].maxStress) : -1.0,
               (int)this->m_triangleInfoTearing.size() > 258 ? (double)Real(this->m_triangleInfoTearing[258].maxStress) : -1.0,
               (int)this->m_triangleInfoTearing.size() > 443 ? (double)Real(this->m_triangleInfoTearing[443].maxStress) : -1.0);
        fflush(stdout);
    }
}


template <class DataTypes>
void BaseTearingEngine<DataTypes>::updateTriangleInformation()
{
    if (m_triangularFEM == nullptr && m_triangularFEMOptim == nullptr)
        return;

    // Access list of triangles
    const VecTriangles& triangleList = m_topology->getTriangles();

    if (m_triangularFEM)
    {
        // Access list of triangularFEM info per triangle
        helper::ReadAccessor< Data<VecTriangleFEMInformation> > triangleFEMInf(m_triangularFEM->d_triangleInfo);

        if (triangleFEMInf.size() != triangleList.size())
        {
            msg_warning() << "VecTriangleFEMInformation of size: " << triangleFEMInf.size() << " is not the same size as le list of triangles: " << triangleList.size();
            return;
        }

        m_triangleInfoTearing.resize(triangleList.size());
        for (unsigned int i = 0; i < triangleList.size(); i++)
        {
            const TriangleFEMInformation& tFEMinfo = triangleFEMInf[i];
            m_triangleInfoTearing[i].stress = tFEMinfo.stress;
            m_triangleInfoTearing[i].maxStress = tFEMinfo.maxStress; // * tFEMinfo.area;
            m_triangleInfoTearing[i].principalStressDirection = tFEMinfo.principalStressDirection;
        }
    }
    else // m_triangularFEMOptim
    {
        typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<DataTypes>::TriangleState TriangleState;
        typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<DataTypes>::VecTriangleState VecTriangleState;
        typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<DataTypes>::TriangleInfo TriangleInfo;
        typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<DataTypes>::VecTriangleInfo VecTriangleInfo;
        
        // Access list of triangularFEM info per triangle
        helper::ReadAccessor< Data<VecTriangleState> > triangleFEMState(m_triangularFEMOptim->d_triangleState);
        helper::ReadAccessor< Data<VecTriangleInfo> > triangleFEMInf(m_triangularFEMOptim->d_triangleInfo);
        if (triangleFEMInf.size() != triangleList.size())
        {
            msg_warning() << "VecTriangleFEMInformation of size: " << triangleFEMInf.size() << " is not the same size as le list of triangles: " << triangleList.size();
            return;
        }

        m_triangleInfoTearing.resize(triangleList.size());
        for (unsigned int i = 0; i < triangleList.size(); i++)
        {
            TriangleState tState = triangleFEMState[i];
            TriangleInfo tInfo = triangleFEMInf[i];
            m_triangleInfoTearing[i].stress = tState.stress;
            m_triangularFEMOptim->getTrianglePrincipalStress(i, m_triangleInfoTearing[i].maxStress, m_triangleInfoTearing[i].principalStressDirection);
            m_triangleInfoTearing[i].maxStress /= tInfo.ss_factor;
        }
    }
}


// [OPTIM-FEM FIX] see the declaration in BaseTearingEngine.h. The three
// computeVertexBy* vertex-pick methods used to read m_triangularFEM's
// d_triangleInfo directly; with the Optim FEM bound (m_triangularFEM == nullptr)
// that null-dereferenced the first frame a triangle crossed the threshold. This
// centralises the (area, maxStress) lookup for whichever FEM is bound.
template <class DataTypes>
void BaseTearingEngine<DataTypes>::pickTriangleStats(unsigned int idx, Real& area, Real& maxStress) const
{
    area = Real(0.0);
    maxStress = Real(0.0);

    if (m_triangularFEM)
    {
        // ORIGINAL behaviour, verbatim: same accessor, same index (idx, the
        // loop counter - their existing convention), same TriangleFEMInformation
        // fields. The non-Optim reference path is bit-for-bit unchanged.
        helper::ReadAccessor< Data<VecTriangleFEMInformation> > triangleFEMInf(m_triangularFEM->d_triangleInfo);
        if (idx < triangleFEMInf.size())
        {
            area = triangleFEMInf[idx].area;
            maxStress = triangleFEMInf[idx].maxStress;
        }
        return;
    }

    if (m_triangularFEMOptim)
    {
        // Optim FEM: rest area from its TriangleInfo (the rest frame stores the
        // triangle as (0,0),(bx,0),(cx,cy) -> area = 0.5*bx*cy) and the
        // per-triangle stress from the stage-1 table m_triangleInfoTearing,
        // which updateTriangleInformation() fills for BOTH FEMs (ss_factor
        // already applied) - the same number the engine thresholds on.
        typedef typename sofa::component::solidmechanics::fem::elastic::TriangularFEMForceFieldOptim<DataTypes>::VecTriangleInfo OptimVecTriangleInfo;
        helper::ReadAccessor< Data<OptimVecTriangleInfo> > triangleFEMInf(m_triangularFEMOptim->d_triangleInfo);
        if (idx < triangleFEMInf.size())
            area = Real(0.5) * triangleFEMInf[idx].bx * triangleFEMInf[idx].cy;
        if (idx < m_triangleInfoTearing.size())
            maxStress = m_triangleInfoTearing[idx].maxStress;
    }
}


template<class DataTypes>
typename DataTypes::Coord BaseTearingEngine<DataTypes>::computeFractureDirection(const Coord& principleStressDirection)
{
    Coord fracture_direction = { 0.0, 0.0, 0.0 };

    if (m_maxStressTriangleIndex == InvalidID) {
        return fracture_direction;
    }

    const Triangle& VertexIndicies = m_topology->getTriangle(m_maxStressTriangleIndex);

    Index B_id = sofa::InvalidID;
    Index C_id = sofa::InvalidID;

    for (sofa::Index vertex_id = 0; vertex_id < 3; vertex_id++)
    {
        if (VertexIndicies[vertex_id] == m_maxStressVertexIndex)
        {
            B_id = VertexIndicies[(vertex_id + 1) % 3];
            C_id = VertexIndicies[(vertex_id + 2) % 3];
            break;
        }
    }
    
    helper::ReadAccessor< Data<VecCoord> > x(d_input_positions);
    Coord A = x[m_maxStressVertexIndex];
    Coord B = x[B_id];
    Coord C = x[C_id];

    Coord triangleNormal = sofa::type::cross(B - A, C - A);
    fracture_direction = sofa::type::cross(triangleNormal, principleStressDirection);

    return fracture_direction;
}


template <class DataTypes>
void BaseTearingEngine<DataTypes>::computeEndPoints(const Coord& Pa, const Coord& fractureDirection, Coord& Pb, Coord& Pc)
{
    Real norm_fractureDirection = fractureDirection.norm();
    Pb = Pa + d_fractureMaxLength.getValue() / norm_fractureDirection * fractureDirection;
    Pc = Pa - d_fractureMaxLength.getValue() / norm_fractureDirection * fractureDirection;
}


template <class DataTypes>
void BaseTearingEngine<DataTypes>::computeTriangleToSkip()
{
    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);

    using constantFF = sofa::component::mechanicalload::ConstantForceField<DataTypes>;
    using fixC = sofa::component::constraint::projective::FixedProjectiveConstraint<DataTypes>;
    
    vector<constantFF*>  _constantForceFields;
    this->getContext()->template get< constantFF >(&_constantForceFields, sofa::core::objectmodel::BaseContext::SearchUp);

    vector<fixC*> _fixConstraints;
    this->getContext()->template get< fixC >(&_fixConstraints, sofa::core::objectmodel::BaseContext::SearchUp);

    std::set<Index> vertexToSkip;
   
    
    for (fixC* compo : _fixConstraints)
    {
        const vector<Index>& _indices = compo->d_indices.getValue();
        for (Index vId : _indices)
        {
            vertexToSkip.insert(vId);
        }
    }
    
    for (Index vId : vertexToSkip)
    {
        const vector<Index>& triangleAroundVertex_i = m_topology->getTrianglesAroundVertex(vId);
       
        for (unsigned int j = 0; j < triangleAroundVertex_i.size(); j++)
        {
            
            if (std::find(triangleToSkip.begin(), triangleToSkip.end(), triangleAroundVertex_i[j]) == triangleToSkip.end())
                triangleToSkip.push_back(triangleAroundVertex_i[j]);
        }
    }
   
}

template<class DataTypes>
inline void BaseTearingEngine<DataTypes>::processTjunctionTriangle(const vector<vector<int>>& TjunctionTriangle, helper::WriteAccessor<Data<vector<Index>>>& triangleToSkip)
{
    for (unsigned int i = 0; i < TjunctionTriangle.size(); i++)
    {
        if (TjunctionTriangle[i][0] == m_tearingAlgo->getFractureNumber())
        {
            if (std::find(triangleToSkip.begin(), triangleToSkip.end(), TjunctionTriangle[i][1]) == triangleToSkip.end())
            {
                triangleToSkip.push_back(TjunctionTriangle[i][1]);
                
            }
        }
    }

}

template<class DataTypes>
inline Index BaseTearingEngine<DataTypes>::computeVertexByArea_WeightedAverage(const Triangle& selectedTriangle)
{
    constexpr size_t numVertices = 3;
    sofa::type::vector<Real>  StressPerVertex(numVertices);

    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);

    for (unsigned int i = 0; i < numVertices; i++)
    {
       
        const vector<Index>& trianglesAround = m_topology->getTrianglesAroundVertex(selectedTriangle[i]);
        sofa::type::vector<Index> ValidTrianglesAround;

        for (unsigned int tri = 0; tri < trianglesAround.size(); tri++)
        {
            // Check if the current triangle is not in triangleToSkip
            if (std::find(triangleToSkip.begin(), triangleToSkip.end(), trianglesAround[tri]) == triangleToSkip.end())
            {
                // Add the triangle to ValidTrianglesAround
                ValidTrianglesAround.push_back(trianglesAround[tri]);
            }
        }


        Real averageStress = 0.0;
        double sumArea = 0.0;

        for (unsigned int triID = 0; triID < ValidTrianglesAround.size(); triID++)
        {
            Real triArea = Real(0.0), triStress = Real(0.0);
            pickTriangleStats(triID, triArea, triStress);

            if (triArea)
            {
                averageStress += (fabs(triStress) * triArea);
                sumArea += triArea;
            }
        }

        if (sumArea)
            averageStress /= sumArea;

        StressPerVertex[i] = averageStress;

    }
    Index k = (StressPerVertex[0] > StressPerVertex[1]) ? 0 : 1;
    k = (StressPerVertex[k] > StressPerVertex[2]) ? k : 2;

    return selectedTriangle[k];
}


template<class DataTypes>
inline Index BaseTearingEngine<DataTypes>::computeVertexByUnweightedAverage(const Triangle& selectedTriangle)
{
    constexpr size_t numVertices = 3;
    sofa::type::vector<Real>  StressPerVertex(numVertices);

    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);

    for (unsigned int i = 0; i < numVertices; i++)
    {
        const vector<Index>& trianglesAround = m_topology->getTrianglesAroundVertex(selectedTriangle[i]);
        sofa::type::vector<Index> ValidTrianglesAround;

        for (unsigned int tri = 0; tri < trianglesAround.size(); tri++)
        {
            // Check if the current triangle is not in triangleToSkip
            if (std::find(triangleToSkip.begin(), triangleToSkip.end(), trianglesAround[tri]) == triangleToSkip.end())
            {
                // Add the triangle to ValidTrianglesAround
                ValidTrianglesAround.push_back(trianglesAround[tri]);
            }
        }

        
        Real averageStress = 0.0;       
        for (unsigned int triID = 0 ; triID < ValidTrianglesAround.size() ; triID++)
        {
            Real triArea = Real(0.0), triStress = Real(0.0);
            pickTriangleStats(triID, triArea, triStress);

            if (triArea)
                averageStress += fabs(triStress);
            
        }

        StressPerVertex[i] = averageStress;
    }

    Index k = (StressPerVertex[0] > StressPerVertex[1]) ? 0 : 1;
    k = (StressPerVertex[k] > StressPerVertex[2]) ? k : 2;

    return selectedTriangle[k];
}


template<class DataTypes>
inline Index BaseTearingEngine<DataTypes>::computeVertexByInverseDistance_WeightedAverage(const Triangle& selectedTriangle)
{
    constexpr size_t numVertices = 3;
    sofa::type::vector<Real>  StressPerVertex(numVertices);

    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);

    size_t fanSz[3] = { 0, 0, 0 };
    for (unsigned int i = 0; i < numVertices; i++)
    {
        std::vector<double> weight;
        sofa::type::vector<TriangleID> ValidTrianglesAround;
        calculate_inverse_distance_weights(weight, selectedTriangle[i], ValidTrianglesAround);
        fanSz[i] = ValidTrianglesAround.size();
 
        Real averageStress = 0.0;
        
        for (unsigned int triID=0; triID < ValidTrianglesAround.size(); triID++)
        {
            Real triArea = Real(0.0), triStress = Real(0.0);
            pickTriangleStats(triID, triArea, triStress);

            if (triArea)
            {
                averageStress += (fabs(triStress) * weight[triID]);
            }
        }
        
        StressPerVertex[i] = averageStress;
    }

    if (getenv("SOFA_TEARING_SEED_PROBE") != nullptr)
    {
        printf("[seed-probe] off-scores sd=(%.17g,%.17g,%.17g) tri=(%d,%d,%d) fanN=(%d,%d,%d) skipN=%d\n",
               (double)StressPerVertex[0], (double)StressPerVertex[1], (double)StressPerVertex[2],
               (int)selectedTriangle[0], (int)selectedTriangle[1], (int)selectedTriangle[2],
               (int)fanSz[0], (int)fanSz[1], (int)fanSz[2],
               (int)triangleToSkip.size());
        fflush(stdout);
    }

    Index k = (StressPerVertex[0] > StressPerVertex[1]) ? 0 : 1;
    k = (StressPerVertex[k] > StressPerVertex[2]) ? k : 2;

    return selectedTriangle[k];    
}


template<class DataTypes>
inline void BaseTearingEngine<DataTypes>::calculate_inverse_distance_weights(std::vector<double>& result,
    const Index vertexId, sofa::type::vector<TriangleID>& ValidTrianglesAround)
{
    const vector<Index>& trianglesAround = m_topology->getTrianglesAroundVertex(vertexId);
   
    helper::WriteAccessor< Data<vector<Index>> >triangleToSkip(d_trianglesToIgnore);
    for (unsigned int tri=0;  tri < trianglesAround.size(); tri++)
    {
        // Check if the current triangle is not in triangleToSkip
        if (std::find(triangleToSkip.begin(), triangleToSkip.end(), trianglesAround[tri]) == triangleToSkip.end())
        {
            // Add the triangle to ValidTrianglesAround
            ValidTrianglesAround.push_back(trianglesAround[tri]);
        }
    }


    const auto& triangles = m_topology->getTriangles();
    constexpr size_t numVertices = 3;

     helper::ReadAccessor< Data<VecCoord> > x(d_input_positions);
     
     const Coord p = x[vertexId];

    for (TriangleID valTriId : ValidTrianglesAround)
    {
        const Triangle& valTri = triangles[valTriId];
        sofa::type::vector<Index> VertexIndicies(numVertices);

        Coord baryCenter = (x[valTri[0]]+ x[valTri[1]]+ x[valTri[2]]) / 3.0;
        double distance = sqrt(pow(baryCenter[0] - p[0], 2) + pow(baryCenter[1] - p[1], 2) + pow(baryCenter[2] - p[2], 2));

        // Avoid division by zero, add a small epsilon
        double epsilon = 1e-8; double weight;
        if (distance < epsilon)
        {
            msg_warning() << " Center of triangle " << valTriId << "is very close to the point!";
            weight = 1 / (distance + epsilon);
        }
        else
            weight = 1 / distance;

        result.push_back(weight);
    }
}



template <class DataTypes>
void BaseTearingEngine<DataTypes>::clearFracturePath()
{
    m_fracturePath.ptA = Vec3();
    m_fracturePath.ptB = Vec3();
    m_fracturePath.ptC = Vec3();

    m_fracturePath.triIdA = InvalidID;
    m_fracturePath.triIdB = InvalidID;
    m_fracturePath.triIdC = InvalidID;

    m_fracturePath.pointsToAdd.clear();
    m_fracturePath.pathOk = false;
}


template <class DataTypes>
void BaseTearingEngine<DataTypes>::handleEvent(sofa::core::objectmodel::Event* event)
{
    if (sofa::core::objectmodel::KeypressedEvent* ev = dynamic_cast<sofa::core::objectmodel::KeypressedEvent*>(event))
    {
        // Bypass to perform fracture by pressing Ctrl + C
        if (ev->getKey() == 'C')
        {
            algoFracturePath();
        }
        return;
    }
    else if (!simulation::AnimateEndEvent::checkEventType(event))
    {
        return; // We only launch computation at end of a simulation step
    }

    if (m_tearingAlgo->getFractureNumber() > d_nbFractureMax.getValue()) // reach the end of the engine behavior
        return;

    // Hack: we access one output value to force the engine to call doUpdate()
    if (d_maxStress.getValue() == Real(0.0))
        return;

    // main method to compute the possible fracture if a triangle has reached threshold
    computeFracturePath();


    // Perform fracture every d_stepModulo
    int step = d_stepModulo.getValue();
    if (m_stepCounter > step)
    {
        m_stepCounter = 0;
        algoFracturePath();
    }
}


template <class DataTypes>
void BaseTearingEngine<DataTypes>::draw(const core::visual::VisualParams* vparams)
{     
    const auto stateLifeCycle = vparams->drawTool()->makeStateLifeCycle();

    //if (vparams->displayFlags().getShowWireFrame())
    vparams->drawTool()->setPolygonMode(0, true);

    if (d_showTearableCandidates.getValue())
    {
        const VecTriangles& triangleList = m_topology->getTriangles();
        helper::ReadAccessor< Data<vector<Index>> > candidate(d_triangleIdsOverThreshold);
        helper::ReadAccessor< Data<VecCoord> > x(d_input_positions);

        std::vector<Vec3> tearTriangles;
        sofa::type::RGBAColor color(0.0f, 0.0f, 1.0f, 1.0f);  // (R, G, B, alpha)
        std::vector<Vec3> maxStressTri; 
        sofa::type::RGBAColor color2(0.0f, 1.0f, 0.0f, 1.0f);
        
        // draw candidates in blue and selected triangle in green
        if (candidate.size() > 0)
        {
            for (unsigned int i = 0; i < candidate.size(); i++)
            {
                const Triangle& tri = triangleList[candidate[i]];
                Coord Pa = x[tri[0]];
                Coord Pb = x[tri[1]];
                Coord Pc = x[tri[2]];
                if (candidate[i] == m_maxStressTriangleIndex)
                {
                    maxStressTri.push_back(Pa);
                    maxStressTri.push_back(Pb);
                    maxStressTri.push_back(Pc);
                }
                else
                {
                    tearTriangles.push_back(Pa);
                    tearTriangles.push_back(Pb);
                    tearTriangles.push_back(Pc);
                }
            }

            vparams->drawTool()->drawTriangles(tearTriangles, color);
            vparams->drawTool()->drawTriangles(maxStressTri, color2);
        }

        // draw triangles ignored in red
        const VecIDs& triIds = d_trianglesToIgnore.getValue();
        std::vector<Vec3> verticesIgnore;
        sofa::type::RGBAColor colorIgnore(1.0f, 0.0f, 0.0f, 1.0f);

        for (auto triId : triIds)
        {
            Coord Pa = x[triangleList[triId][0]];
            Coord Pb = x[triangleList[triId][1]];
            Coord Pc = x[triangleList[triId][2]];
            verticesIgnore.push_back(Pa);
            verticesIgnore.push_back(Pb);
            verticesIgnore.push_back(Pc);
        }
        vparams->drawTool()->drawTriangles(verticesIgnore, colorIgnore);
    }


    if (d_showFracturePath.getValue())
    {
        if (m_maxStressTriangleIndex != InvalidID)
        {
            helper::ReadAccessor< Data<VecCoord> > x(d_input_positions);

            Coord principalStressDirection = m_triangleInfoTearing[m_maxStressTriangleIndex].principalStressDirection;
            Coord Pa = x[m_maxStressVertexIndex];
            Coord Pb = m_fracturePath.ptB;
            Coord Pc = m_fracturePath.ptC;
            
            vector<Coord> points;
            points.push_back(Pb);
            points.push_back(Pa);
            points.push_back(Pa);
            points.push_back(Pc);
            // [24.12 shim] the v25.12 DrawTool accepts vector<Coord> (double); v24.12's
            // takes vector<Vec3> (float) - converted here in the draw diagnostic only.
            {
                std::vector<Vec3> pointsF;
                for (const auto& p : points) pointsF.push_back(Vec3((float)p[0], (float)p[1], (float)p[2]));
                // Blue == computed fracture path using d_fractureMaxLength
                vparams->drawTool()->drawPoints(pointsF, 10, sofa::type::RGBAColor(0, 1, 0, 1));
                vparams->drawTool()->drawLines(pointsF, 1, sofa::type::RGBAColor(0.2, 1, 0, 1));
            }

            //---------------------------------------------------------------------------------------------------
            // Green == principal stress direction
            vector<Coord> pointsDir;
            pointsDir.push_back(Pa);
           
            pointsDir.push_back(Pa + 100.0*(principalStressDirection));
            {
                std::vector<Vec3> pointsDirF;
                for (const auto& p : pointsDir) pointsDirF.push_back(Vec3((float)p[0], (float)p[1], (float)p[2]));
                vparams->drawTool()->drawPoints(pointsDirF, 10, sofa::type::RGBAColor(0, 1, 0.4, 1));
                vparams->drawTool()->drawLines(pointsDirF, 1, sofa::type::RGBAColor(0, 1, 0.8, 1));
            }
            
            if (m_fracturePath.pathOk)
            {
                std::vector<Vec3> pointsPath;
                for (auto ptA : m_fracturePath.pointsToAdd)
                {
                    sofa::type::Vec3 vecG = sofa::type::Vec3(0.0, 0.0, 0.0);
                    sofa::Size nbr = ptA->m_ancestors.size();
                    for (int i = 0; i < nbr; ++i)
                    {

                        vecG += x[ptA->m_ancestors[i]] * ptA->m_coefs[i];
                    }
                    pointsPath.push_back(vecG);
                }
                vparams->drawTool()->drawSpheres(pointsPath, 0.01, sofa::type::RGBAColor::red());
            }
        }
    }
}

} //namespace sofa::component::engine
