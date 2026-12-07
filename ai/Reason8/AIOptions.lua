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
--   army_model           Whether the army model answers threats (ADR 0006).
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
--   economy_first        Whether a structure that is not economy is built at
--                        low priority while the team stalls; on unless turned
--                        off, so that games can measure the rule.
--   factory_guard_limits Whether a builder guards a factory only while it is
--                        the bottleneck, and for at most a minute; on unless
--                        turned off, so that games can measure the limits.
--   help_unfinished_factory
--                        Whether a factory order helps build an unfinished
--                        factory of the same type instead of starting
--                        another; on unless turned off, so that games can
--                        measure the rule.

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
		def = 8,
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
		key = 'army_model',
		name = 'Army model',
		desc = 'Whether the army model answers threats with the army when the AI folder has one (reason8/army.r8army); off: BARb\'s military manager keeps the whole army.\nkey: army_model',
		type = 'list',
		def = 'off',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'The army model sends, pulls back and moves army units to answer threats',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'BARb\'s military manager keeps the army',
			},
		},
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
	{
		key = 'economy_first',
		name = 'Economy first',
		desc = 'Whether, while the team stalls on metal or energy, a structure that is not an extractor, a geothermal plant or another energy building is built at low priority.\nkey: economy_first',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'The economy is built first while the team stalls',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'Every structure at normal priority',
			},
		},
	},
	{
		key = 'factory_guard_limits',
		name = 'Factory guard limits',
		desc = 'Whether a builder guards a factory only while the factory is the bottleneck (it builds and the team can spend faster), and for at most a minute.\nkey: factory_guard_limits',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'Guards only of a factory that needs help, ended when it no longer does or after a minute',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'A guard whenever the model chooses one, until the factory is no longer the team\'s',
			},
		},
	},
	{
		key = 'help_unfinished_factory',
		name = 'Help unfinished factory',
		desc = 'Whether a builder ordered to build a factory helps build one of the same type the team has under construction, wherever it is, instead of starting another.\nkey: help_unfinished_factory',
		type = 'list',
		def = 'on',
		items = {
			{
				key = 'on',
				name = 'On',
				desc = 'No second factory of a type while one is under construction',
			},
			{
				key = 'off',
				name = 'Off',
				desc = 'A factory is placed as any other structure',
			},
		},
	},
}

return options
