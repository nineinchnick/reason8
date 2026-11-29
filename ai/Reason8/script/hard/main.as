// Reason8: a copy of BARb's script/hard/main.as (Beyond All Reason,
// luarules/configs/BARb/stable) with hooks for the Reason8 bot. Every
// change is marked "Reason8:". reason8/bot/build.py refuses to build when the
// stock file differs from the one this copy was made from (see ../../base.json).
#include "manager/military.as"
#include "manager/builder.as"
#include "manager/factory.as"
#include "manager/economy.as"
#include "../common.as"


namespace Main {

void AiMain()  // Initialize config params
{
	for (Id defId = 1, count = ai.GetDefCount(); defId <= count; ++defId) {
		CCircuitDef@ cdef = ai.GetCircuitDef(defId);
		if (cdef.costM >= 200.f && !cdef.IsMobile() && aiEconomyMgr.GetEnergyMake(cdef) > 1.f)
			cdef.AddAttribute(Unit::Attr::BASE.type);  // Build heavy energy at base
	}

	// Example of user-assigned custom attributes
	array<string> names = {Factory::armalab, Factory::coralab, Factory::armavp, Factory::coravp,
		Factory::armaap, Factory::coraap, Factory::armasy, Factory::corasy, Factory::legadvshipyard,
		Factory::legalab, Factory::legavp, Factory::legaap}; 
	for (uint i = 0; i < names.length(); ++i) {
		CCircuitDef@ cdef = ai.GetCircuitDef(names[i]);
		if (cdef !is null)
			Factory::userData[cdef.id].attr |= Factory::Attr::T2;
	}
	names = {Factory::armshltx, Factory::corgant, Factory::leggant};
	for (uint i = 0; i < names.length(); ++i) {
		CCircuitDef@ cdef = ai.GetCircuitDef(names[i]);
		if (cdef !is null)
			Factory::userData[cdef.id].attr |= Factory::Attr::T3;
	}

	Init::EnableWallTargets();
}

void AiUpdate()  // SlowUpdate, every 30 frames with initial offset of skirmishAIId
{
	Reason8::Update();  // Reason8: the state log and first contact, once a second
}

}  // namespace Main
