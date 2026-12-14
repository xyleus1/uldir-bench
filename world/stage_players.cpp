// Installed only in the pinned research realm. The roster is mounted on the opening template.
#include "AccountMgr.h"
#include "AzeriteEmpoweredItem.h"
#include "BattlenetAccountMgr.h"
#include "CharacterPackets.h"
#include "DatabaseEnv.h"
#include "DB2Stores.h"
#include "Item.h"
#include "MotionMaster.h"
#include "ObjectMgr.h"
#include "Timer.h"
#include "Player.h"
#include "ScriptMgr.h"
#include "WorldSession.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iomanip>
#include <map>
#include <stdexcept>

namespace {
void require(bool condition, char const* error)
{
    if (!condition)
        throw std::runtime_error(error);
}

template <typename Database, typename Transaction>
void commit_opening(Database& database, Transaction transaction)
{
    auto result = database.AsyncCommitTransaction(std::move(transaction));
    require(result.m_future.wait_for(std::chrono::seconds(30)) == std::future_status::ready,
        "opening database transaction timed out");
    require(result.m_future.get(), "opening database transaction failed");
}

void equip(Player& player, std::istream& input)
{
    unsigned slot, entry, count;
    input >> slot >> entry;
    uint16 destination = (uint16(INVENTORY_SLOT_BAG_0) << 8) | slot;
    require(slot < EQUIPMENT_SLOT_END && bool(sObjectMgr->GetItemTemplate(entry)), "missing item template");
    if (player.GetItemByPos(INVENTORY_SLOT_BAG_0, slot))
        player.DestroyItem(INVENTORY_SLOT_BAG_0, slot, false);
    Item* item = player.EquipNewItem(destination, entry, ItemContext(0), false);
    require(item != nullptr, "could not equip opening item");
    unsigned id;
    input >> count;
    for (unsigned i = 0; i < count; ++i) {
        input >> id;
        item->AddBonuses(id);
    }
    input >> count;
    require(count <= 3, "invalid gems");
    for (unsigned i = 0; i < count; ++i) {
        ItemDynamicFieldGems gem{};
        input >> gem.ItemId;
        item->SetGem(i, &gem, player.getLevel());
    }
    input >> id;
    if (id)
        item->SetEnchantment(PERM_ENCHANTMENT_SLOT, id, 0, 0);
    input >> count;
    for (unsigned i = 0; i < count; ++i) {
        input >> id;
        if (auto armor = item->ToAzeriteEmpoweredItem()) {
            int tier = armor->GetTierForAzeritePower(Classes(player.getClass()), id);
            if (tier >= 0)
                armor->SetSelectedAzeritePower(tier, id);
        }
    }
    require(bool(input), "incomplete opening item");
}

void stage(std::istream& input, std::ostream& receipt)
{
    std::ofstream journal("/opening/journal.txt");
    unsigned encounters = 0;
    for (auto instance : sJournalInstanceStore) {
        if (instance->MapID != 1861)
            continue;
        journal << instance->Name->Str[LOCALE_enUS] << '\n' << instance->Description->Str[LOCALE_enUS] << '\n';
        for (auto encounter : sJournalEncounterStore) {
            if (encounter->JournalInstanceID != instance->ID)
                continue;
            journal << '\n' << encounter->Name->Str[LOCALE_enUS] << '\n' << encounter->Description->Str[LOCALE_enUS] << '\n';
            ++encounters;
        }
    }
    require(encounters >= 8 && bool(journal), "missing English Uldir encounter journal");
    std::ofstream abilities("/opening/abilities.txt");
    auto exit = sObjectMgr->GetAreaTrigger(-112);
    auto entrance = sObjectMgr->GetAreaTrigger(-111);
    require(exit && exit->target_mapId == 1642, "missing Uldir exit to Zandalar");
    require(entrance && entrance->target_mapId == 1861, "missing Uldir entrance trigger");
    auto portal = WorldDatabase.Query("SELECT position_x,position_y FROM areatrigger WHERE guid=111 AND map_id=1642");
    require(bool(portal), "missing exterior portal spawn");
    float facing = std::atan2((*portal)[1].GetFloat() - exit->target_Y, (*portal)[0].GetFloat() - exit->target_X);
    receipt << std::setprecision(10) << exit->target_X << ' ' << exit->target_Y << ' ' << exit->target_Z << ' ' << facing << '\n';
    for (unsigned n = 0; n < 20; ++n) {
        std::string name, email, password, game;
        unsigned cls, race, spec, count;
        require(bool(input >> name >> email >> password >> cls >> race >> spec >> count), "incomplete opening roster");
        require(Battlenet::AccountMgr::CreateBattlenetAccount(email, password, &game) == AccountOpResult::AOR_OK,
            "opening account already exists or could not be created");
        uint32 account = AccountMgr::GetId(game);
        require(account != 0, "missing ordinary game account");
        uint32 bnet = Battlenet::AccountMgr::GetId(email);
        WorldSession session(account, std::move(game), bnet, nullptr, SEC_PLAYER,
            7, 0, "Win", LOCALE_enUS, 0, false, AuthFlags(0), std::move(email));
        WorldPackets::Character::CharacterCreateInfo create(name, race, cls, GENDER_MALE, 0, 0, 0, 0, 0, 0);
        auto cleanup = [](Player* p){ p->CleanupsBeforeDelete(); delete p; };
        std::unique_ptr<Player, decltype(cleanup)> player(new Player(&session), cleanup);
        player->GetMotionMaster()->Initialize();
        require(player->Create(sObjectMgr->GetGenerator<HighGuid::Player>().Generate(), &create), "native character creation failed");
        auto specialization = sChrSpecializationStore.LookupEntry(spec);
        require(specialization && unsigned(specialization->ClassID) == cls, "invalid class specialization");
        player->SetActiveTalentGroup(specialization->OrderIndex);
        player->SetPrimarySpecialization(spec);
        player->GiveLevel(120);
        player->LearnSpecializationSpells();
        for (unsigned tier = 0; tier < MAX_TALENT_TIERS; ++tier) {
            bool selected = false;
            for (unsigned column = 0; column < MAX_TALENT_COLUMNS && !selected; ++column) {
                for (auto talent : sDB2Manager.GetTalentsByPosition(cls, tier, column)) {
                    int32 cooldown = 0;
                    if (player->LearnTalent(talent->ID, &cooldown) == TALENT_LEARN_OK) {
                        selected = true;
                        break;
                    }
                }
            }
        }
        if (cls == CLASS_MONK)
            player->LearnSpell(100780, false);
        player->SetRaidDifficultyID(Difficulty(16));
        player->setCinematic(1);
        for (unsigned i = 0; i < count; ++i)
            equip(*player, input);
        player->SetFullHealth();
        player->SetAtLoginFlag(AT_LOGIN_FIRST);
        std::map<uint32, SpellEntry const*> known;
        for (auto const& pair : player->GetSpellMap())
            if (!pair.second->disabled && pair.second->active)
                if (auto spell = sSpellStore.LookupEntry(pair.first))
                    known.emplace(pair.first, spell);
        abilities << '\n' << name << '\n';
        for (auto const& pair : known)
            abilities << pair.first << "  " << pair.second->Name->Str[LOCALE_enUS] << "  "
                      << pair.second->Description->Str[LOCALE_enUS] << '\n';
        auto login = LoginDatabase.BeginTransaction();
        auto chars = CharacterDatabase.BeginTransaction();
        player->SaveToDB(login, chars, true);
        commit_opening(LoginDatabase, std::move(login));
        commit_opening(CharacterDatabase, std::move(chars));
        receipt << player->GetGUID().GetCounter() << ' ' << account << ' ' << name << '\n';
    }
}
}

class UldirOpeningScript : public WorldScript
{
public:
    UldirOpeningScript() : WorldScript("uldir_opening") { }
    void OnStartup() override
    {
        if (!std::getenv("ULDIR_PREPARE_OPENING"))
            return;
        try {
            std::ifstream input("/opening/roster");
            std::ofstream receipt("/opening/receipt.tmp");
            stage(input, receipt);
            receipt.close();
            require(bool(receipt), "opening receipt write failed");
            require(std::rename("/opening/receipt.tmp", "/opening/receipt") == 0, "opening receipt rename failed");
        } catch (std::exception const& error) {
            std::ofstream("/opening/failure") << error.what() << '\n';
        }
    }
};
void AddSC_uldir_opening() { new UldirOpeningScript(); }
