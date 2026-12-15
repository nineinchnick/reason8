-- Options of the Reason8 AI: the same keys BARb (CircuitAI) reads.
--
-- Two defaults differ from BARb's:
--   game_config = false  The scripts and configs next to the library are the
--                        only copy; the game archive has none for this AI.
--   profile     = hard   The only profile the variant is built with.
--
-- These are Reason8's own, read by our BARb library:
--   command_budget       How the AI keeps to the action budget of ADR 0004.
--   reaction_delays      Whether idle units wait as long as a player takes
--                        to notice them (ADR 0004).
--   skill                The player's skill the model is told (ADR 0007);
--                        empty: the 90th percentile of the players it was
--                        trained on.
--   batch_cap            The most orders of a batch the neural policy gives
--                        (ADR 0006); 1: one order a decision.
--   army_control         Who commands the army (ADR 0006): BARb's military
--                        manager, the army model for threats, or the bot's
--                        own controller for the whole army: the player
--                        army models, or the army's general.
--   other_as_fight       With army_control=player, whether the controller's
--                        other-command class becomes an attack-move (a
--                        labelled stopgap); on unless turned off.
--   clamp_game_time      With army_control=player or general, whether the
--                        models read any time after the last they were
--                        trained on (minute 20, the general's 18:00) as that
--                        time (a labelled stopgap); on unless turned off.
--   general_tilt         With army_control=general, how far forward the
--                        general's shares are tilted: 0 (the default), a
--                        fixed beta, or explore (a beta drawn per 3-minute
--                        block).
--   general_tilt_levels  The betas explore draws from, separated by
--                        commas; 0,3 by default.
--   general_tilt_scale   The tilt's scale: a beta of 1 adds this times a
--                        cell's way to the enemy to its score; empty: the
--                        general's manifest's.
--   general_diagnostic   A diagnostic for the general, not for play: off (the
--                        default) or retreat (hurt units go back to a haven
--                        by BARb's threshold until repaired).
--   general_retreat      off (the default) or learned: a hit unit whose risk
--                        of dying, by the trees of the general's folder, is
--                        at or above the cut goes back to a haven until
--                        repaired; replaces general_diagnostic's retreat.
--   general_retreat_cut  The learned retreat's cut; empty: the manifest's.
--   team_pings           Whether the bot marks big fights on the map for its
--                        team; on unless turned off.
--   share_builders       Whether the bot gives second-tier builders to its
--                        team, pays for one and takes the tech role of a
--                        side without a tech seat (ADR 0021); on unless
--                        turned off.
--   log_inputs           Whether the full inputs of every few decisions are
--                        logged, for `reason8 bot check` to compare with a
--                        state export; off in a lobby game.
--   event_file           Whether the library writes its events to a file of
--                        its own (docs/reference/event-file.md); on by default.

local options = {
	{
		key = 'performance',
		name = 'Performance Relevant Settings',
		desc = 'These settings may be relevant for both CPU usage and AI difficulty.',
		type = 'section',
	},
	{
		key = 'cheating',
		name = 'LOS vision',
		desc = 'Enable global sight. Reason8 is meant to play without it.',
		type = 'bool',
		section = 'performance',
		def = false,
	},
	{
		key = 'comm_merge',
		name = 'Merge neighbour AIs',
		desc = 'Merge spatially close ally commanders of this AI',
		type = 'bool',
		section = 'performance',
		def = false,
	},
	{
		key = 'ally_base',
		name = 'Avoid building in allied bases',
		desc = 'Do not build units near allied factories',
		type = 'bool',
		section = 'performance',
		def = true,
	},
	{
		key = 'disabledunits',
		name = 'Disabled units',
		desc = 'Disable usage of specific units.\nSyntax: armwar+armpw+raveparty\nkey: disabledunits',
		type = 'string',
		def = '',
	},
	{
		key = 'game_config',
		name = 'Load game config',
		desc = 'Look for scripts and configs in the game archive first',
		type = 'bool',
		def = false,
	},
	{
		key = 'profile',
		name = 'Profile',
		desc = 'BARb profile the Reason8 bot is built on.\nkey: profile',
		type = 'list',
		def = 'hard',
		items = {
			{
				key = 'hard',
				name = 'Hard',
				desc = 'BARb hard, with the model deciding the builders\' orders',
			},
		},
	},
	{
		key = 'command_budget',
		name = 'Command budget',
		desc = 'How the AI keeps to a strong player\'s action budget (skill 30-40).\nkey: command_budget',
		type = 'list',
		def = 'defer',
		items = {
			{
				key = 'defer',
				name = 'Defer',
				desc = 'Hold commands over the budget and send them later, in order',
			},
			{
				key = 'count',
				name = 'Count',
				desc = 'Only count and log the commands',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'No governor',
			},
		},
	},
	{
		key = 'reaction_delays',
		name = 'Reaction delays',
		desc = 'Whether an idle factory or builder waits as long as a player takes to notice it.\nkey: reaction_delays',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'Idle units wait a delay measured from players (skill 30-40)',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'Idle units get their next order at once',
			},
		},
	},
	{
		key = 'skill',
		name = 'Skill',
		desc = 'The rating of the player the model plays as, when it decides builders\' orders; empty: the 90th percentile of its training players.\nkey: skill',
		type = 'string',
		def = '',
	},
	{
		key = 'batch_cap',
		name = 'Batch cap',
		desc = 'The most orders of one batch the neural policy queues for a builder; 1: one order a decision.\nkey: batch_cap',
		type = 'number',
		def = 16,
		min = 1,
		max = 16,
		step = 1,
	},
	{
		key = 'log_inputs',
		name = 'Log inputs',
		desc = 'Whether the full inputs of every few decisions are logged, for comparing them with a state export; the decisions themselves are always logged.\nkey: log_inputs',
		type = 'list',
		def = 'off',
		items = {
			{
				key = 'off',
				name = 'Off',
				desc = 'The log has the decisions, not their inputs',
			},
			{
				key = 'on',
				name = 'On',
				desc = 'The inputs of every fourth decision and the entities of every 32nd are logged',
			},
		},
	},
	{
		key = 'army_control',
		name = 'Army control',
		desc = 'Who commands the army.\nkey: army_control',
		type = 'list',
		def = 'barb',
		items = {
			{
				key = 'barb',
				name = 'BARb',
				desc = 'BARb\'s military manager commands the whole army',
			},
			{
				key = 'threats',
				name = 'Threats',
				desc = 'The army model (reason8/army.r8army in the AI folder) sends, pulls back and moves army units to answer threats; BARb\'s military manager commands the army otherwise',
			},
			{
				key = 'player',
				name = 'Player',
				desc = 'The bot\'s own controller commands every mobile army unit, as one player; BARb\'s military manager gives them no orders',
			},
			{
				key = 'general',
				name = 'General',
				desc = 'The army\'s general (reason8/army_general in the AI folder) says how much of the army each area of the map holds, and a dispatcher sends the units there; BARb\'s military manager gives them no orders',
			},
		},
	},
	{
		key = 'other_as_fight',
		name = 'Other command as attack-move',
		desc = 'With army control by the player models: whether the clock\'s other-command class sends the units an attack-move to the destination\'s points (a stopgap: the models do not say which command).\nkey: other_as_fight',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'An attack-move to the points',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'No order',
			},
		},
	},
	{
		key = 'clamp_game_time',
		name = 'Clamp game time',
		desc = 'With army control by the player models or the general: whether the models read any time after the last they were trained on (minute 20, the general\'s 18:00) as that time (a stopgap).\nkey: clamp_game_time',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'Minute 20 from then on',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'The game time as it is',
			},
		},
	},
	{
		key = 'general_tilt',
		name = 'General\'s tilt',
		desc = 'With army control by the general: how far forward its shares are tilted. 0 leaves them, a number is a fixed beta, explore draws a beta from general_tilt_levels for each 3-minute block from 1:30 on.\nkey: general_tilt',
		type = 'string',
		def = '0',
	},
	{
		key = 'general_tilt_levels',
		name = 'General\'s tilt levels',
		desc = 'With general_tilt=explore: the betas drawn from, uniformly, separated by commas.\nkey: general_tilt_levels',
		type = 'string',
		def = '0,3',
	},
	{
		key = 'general_tilt_scale',
		name = 'General\'s tilt scale',
		desc = 'With army control by the general: what a beta of 1 adds to a cell\'s score per unit of its way to the enemy; empty takes the general\'s manifest\'s.\nkey: general_tilt_scale',
		type = 'string',
		def = '',
	},
	{
		key = 'general_diagnostic',
		name = 'General\'s diagnostic',
		desc = 'A diagnostic for the army\'s general, not for play: off leaves the matching as it is, retreat sends a unit at or under BARb\'s retreat health for its type back to a haven, out of the matching until it is repaired.\nkey: general_diagnostic',
		type = 'string',
		def = 'off',
	},
	{
		key = 'general_retreat',
		name = 'General\'s retreat',
		desc = 'With army control by the general: off leaves hit units in the matching, learned sends a hit ground or naval unit whose risk of dying in the next 20 s, by the trees in the general\'s folder, is at or above the cut back to a haven, out of the matching until it is repaired.\nkey: general_retreat',
		type = 'string',
		def = 'off',
	},
	{
		key = 'general_retreat_cut',
		name = 'General\'s retreat cut',
		desc = 'With the learned retreat: the risk of dying at or above which a hit unit goes back; empty takes the general\'s manifest\'s.\nkey: general_retreat_cut',
		type = 'string',
		def = '',
	},
	{
		key = 'team_pings',
		name = 'Team pings',
		desc = 'Whether the bot marks big fights on the map for its allies: Bot: Need help, Bot: Held here, Bot: Lost here.\nkey: team_pings',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'A marker when a big fight goes badly, and when one is held or lost',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'No markers',
			},
		},
	},
	{
		key = 'share_builders',
		name = 'Share builders',
		desc = 'Whether the bot gives second-tier builders to teammates that have none, pays the teammate that techs for its own, and takes the tech role when no teammate starts in the tech seat.\nkey: share_builders',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'One builder for each teammate without one, and about a builder\'s price in metal for its own',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'The bot keeps its builders and its metal',
			},
		},
	},
	{
		key = 'event_file',
		name = 'Event file',
		desc = 'Whether the library writes what it did, one JSON line per event, to reason8/events/ in the engine\'s writable data directory.\nkey: event_file',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'One file per game, next to the engine\'s log and demos',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'No file: the engine\'s log only',
			},
		},
	},
}

return options
